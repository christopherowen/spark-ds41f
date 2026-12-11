"""Debug only: per-layer attention outputs of chosen verification steps, TP rank 0.

Loaded by ``zz_spark_layerdump.pth`` in every Python process of the container; it does
nothing unless ``SPARK_LAYERDUMP=1``. ``SPARK_LAYERDUMP_POS0`` lists the first row
positions of the single-request steps to record (comma-separated).

- It wraps ``GPUModelRunner.prepare_attn`` to flag a step whose one request starts at a
  listed position, and records the step's row token ids and positions.
- It re-wraps ``DeepseekV4Attention.forward_mqa`` inside ``eager_break_during_capture``
  (so breakable-graph replays call it). After each target layer's attention it
  synchronizes, reads the layer's first row position, and for a listed one records, per
  row: the attention output's norm and 8 fixed random projections, and for index layers
  the row's sorted top-k selection. The k-th record of a (position, layer) pair belongs
  to the k-th step record at that position. (The forward may run after the next step's
  ``prepare_attn``, so a per-step flag would be stale.)

- For layers 0 and 1 it also wraps ``_cache_context_kv`` (the eager-segment SWA write
  of breakable graphs): it compares the records left at the live slots with a fresh
  encoding of the same kv rows ("write" lines), and after the layer's attention it
  lists the rows whose records changed since the write ("clobbered").

Step records come from every TP rank (``/cache/layerdump/rank<r>.jsonl`` on each node);
layer records from rank 0 only. For the copy-path-band experiment only.
"""

import importlib.abc
import importlib.util
import json
import os
import sys

ENABLED = os.environ.get("SPARK_LAYERDUMP") == "1"
POS0 = {
    int(v) for v in os.environ.get("SPARK_LAYERDUMP_POS0", "").split(",") if v.strip()
}
OUT_DIR = "/cache/layerdump"
STATE = {"step": 0, "flag": None, "rank": None, "out": None, "proj": {}, "failed": False}


def _rank():
    import torch

    if STATE["rank"] is None:
        STATE["rank"] = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
    return STATE["rank"]


def _write(record):
    if STATE["out"] is None:
        os.makedirs(OUT_DIR, exist_ok=True)
        STATE["out"] = open(os.path.join(OUT_DIR, f"rank{_rank()}.jsonl"), "a", buffering=1)
    STATE["out"].write(json.dumps(record) + "\n")


def _guard(fn):
    def run(*args, **kwargs):
        if STATE["failed"]:
            return
        try:
            fn(*args, **kwargs)
        except Exception as exc:  # debug hook: never break the step
            STATE["failed"] = True
            print(f"spark_layerdump: disabled after {exc!r}", file=sys.stderr, flush=True)

    return run


@_guard
def _on_prepare(input_batch):
    import torch

    STATE["step"] += 1
    STATE["flag"] = None
    if input_batch.num_reqs != 1 or not input_batch.num_draft_tokens:
        return
    n = int(input_batch.num_tokens)
    torch.cuda.synchronize()
    pos0 = int(input_batch.positions[0].item())
    if pos0 not in POS0:
        return
    STATE["input_ids"] = input_batch.input_ids
    STATE["positions"] = input_batch.positions
    _write({
        "kind": "step",
        "rank": _rank(),
        "step": STATE["step"],
        "req": input_batch.req_ids[0],
        "rows": n,
        "ids": input_batch.input_ids[:n].tolist(),
        "pos": input_batch.positions[:n].tolist(),
    })


@_guard
def _on_layer(layer, positions, output):
    import torch

    if output is None or positions is None or getattr(layer, "is_draft", False):
        return
    if _rank() != 0 or torch.cuda.is_current_stream_capturing():
        return
    n = int(output.shape[0])
    if n == 0 or n > 64:
        return
    torch.cuda.synchronize()
    pos0 = int(positions[0].item())
    if pos0 not in POS0:
        return
    prefix = getattr(layer, "prefix", "")
    key = (pos0, prefix)
    seen = STATE.setdefault("seen", {})
    occurrence = seen.get(key, 0)
    seen[key] = occurrence + 1
    out = output[:n].reshape(n, -1).float()
    width = out.shape[1]
    record = {
        "kind": "layer",
        "pos0": pos0,
        "occurrence": occurrence,
        "rows": n,
        "layer": int(getattr(layer, "layer_id", -1)),
        "prefix": prefix,
        "width": width,
        "pos": positions[:n].tolist(),
    }
    if width:
        proj = STATE["proj"].get(width)
        if proj is None:
            gen = torch.Generator(device="cpu").manual_seed(1234)
            proj = torch.randn((width, 8), generator=gen).to(out.device)
            STATE["proj"][width] = proj
        record["norm"] = out.norm(dim=1).tolist()
        record["proj"] = (out @ proj).tolist()
    topk = getattr(layer, "topk_indices_buffer", None)
    if topk is not None and getattr(layer, "indexer", None) is not None:
        record["topk"] = torch.sort(topk[:n], dim=1).values.tolist()
    if record["layer"] in (0, 1):
        record["swa"] = _swa_records(layer, n, pos0)
        record["clobbered"] = _clobbered(layer, n)
    if record["layer"] == 0:
        ids = STATE.get("input_ids")
        if ids is not None:
            record["ids_now"] = ids[:n].tolist()
            record["pos_now"] = STATE["positions"][:n].tolist()
    _write(record)


def _layer_pages(layer):
    import torch

    pages = layer.swa_cache_layer.kv_cache.view(torch.uint8)
    if pages.dim() > 2:
        pages = pages.flatten(1)
    return pages, int(layer.swa_cache_layer.block_size)


def _slot_bytes(layer, slots):
    import torch

    pages, ps = _layer_pages(layer)
    lanes = torch.arange(528, device=pages.device)
    safe = slots.long().clamp(min=0)
    return pages[(safe // ps).unsqueeze(1), ((safe % ps) * 528).unsqueeze(1) + lanes]


def _live_slots(layer, n):
    from vllm.forward_context import get_forward_context

    meta = get_forward_context().attn_metadata
    swa = layer._query_metadata(meta[layer.swa_cache_layer.prefix])
    return swa.slot_mapping[:n].clone()


@_guard
def _before_write_checked(layer, kv, positions, box):
    import torch

    if kv is None or positions is None or getattr(layer, "is_draft", False):
        return
    if int(getattr(layer, "layer_id", -1)) not in (0, 1):
        return
    if _rank() != 0 or torch.cuda.is_current_stream_capturing():
        return
    n = int(kv.shape[0])
    if n == 0 or n > 64:
        return
    torch.cuda.synchronize()
    pos0 = int(positions[0].item())
    if pos0 not in POS0:
        return
    box.append({"n": n, "pos0": pos0, "kv": kv[:n].clone(), "pos": positions[:n].clone()})


def _before_write(layer, kv, positions):
    box = []
    _before_write_checked(layer, kv, positions, box)
    return box[0] if box else None


@_guard
def _after_write(layer, before):
    """Compare the records the write left at the live slots with a fresh encoding of
    the same kv rows, and keep them for the post-attention comparison."""
    import torch

    torch.cuda.synchronize()
    n, kv, pos = before["n"], before["kv"], before["pos"]
    slots = _live_slots(layer, n)
    actual = _slot_bytes(layer, slots).clone()
    rotated = kv.clone() if before.get("rotated") else layer._rope(kv.clone(), pos, "kv")
    error = _record_error(actual, rotated)
    mismatch = (error > 0.1).nonzero().flatten().tolist()
    lid = int(layer.layer_id)
    seen = STATE.setdefault("wseen", {})
    occurrence = seen.get((before["pos0"], lid), 0)
    seen[(before["pos0"], lid)] = occurrence + 1
    STATE.setdefault("written", {})[lid] = (slots, actual)
    proj = STATE["proj"].get(512)
    if proj is None:
        gen = torch.Generator(device="cpu").manual_seed(1234)
        proj = torch.randn((512, 8), generator=gen).to(kv.device)
        STATE["proj"][512] = proj
    kvf = kv.float()
    _write({
        "kind": "write",
        "source": "front" if before.get("rotated") else "cache_context_kv",
        "pos0": before["pos0"],
        "occurrence": occurrence,
        "layer": lid,
        "rows": n,
        "slots": slots.tolist(),
        "write_mismatch": mismatch,
        "record_error": [round(v, 4) for v in error.tolist()],
        "kv_norm": kvf.norm(dim=1).tolist(),
        "kv_proj": (kvf @ proj).tolist(),
        "pos": pos.tolist(),
    })


def _record_error(records, kv):
    """Per row: relative error of the decoded SWA record (16 groups of 32 E4M3 values,
    then 16 UE8M0 scales) against the BF16 row it should encode."""
    import torch

    values = records[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(records[:, 512:528].float() - 127.0)
    decoded = (values.view(-1, 16, 32) * scales.unsqueeze(-1)).view(-1, 512)
    ref = kv.float()
    return (decoded - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-12)


def _clobbered(layer, n):
    """Rows whose records changed between this layer's write and the end of its attention."""
    import torch

    written = STATE.get("written", {}).pop(int(getattr(layer, "layer_id", -1)), None)
    if written is None:
        return None
    slots, actual = written
    if slots.shape[0] != n:
        return None
    now = _slot_bytes(layer, slots)
    return (now != actual).any(dim=1).nonzero().flatten().tolist()


def _swa_records(layer, n, pos0):
    """Checksums of the SWA cache records this step's rows wrote (at the metadata's
    slots) and of every position from 130 before the step to its last row (through
    the request's block table), with the SWA metadata the kernels read."""
    import torch
    from vllm.forward_context import get_forward_context

    meta = get_forward_context().attn_metadata
    swa = layer._query_metadata(meta[layer.swa_cache_layer.prefix])
    ps = int(layer.swa_cache_layer.block_size)
    pages = layer.swa_cache_layer.kv_cache.view(torch.uint8)
    if pages.dim() > 2:
        pages = pages.flatten(1)
    rec = 528
    weights = torch.arange(1, rec + 1, device=pages.device, dtype=torch.int64)
    lanes = torch.arange(rec, device=pages.device)

    def sums(slots):
        slots = slots.long()
        valid = slots >= 0
        safe = torch.where(valid, slots, torch.zeros_like(slots))
        rows = pages[(safe // ps).unsqueeze(1), ((safe % ps) * rec).unsqueeze(1) + lanes]
        out = (rows.long() * weights).sum(dim=1)
        return torch.where(valid, out, torch.full_like(out, -1)).tolist()

    slots = swa.slot_mapping[:n]
    bt = swa.block_table[0].long()
    window = torch.arange(max(pos0 - 130, 0), pos0 + n, device=pages.device)
    blocks = bt[window // ps]
    window_slots = blocks * ps + window % ps
    safe = slots.long().clamp(min=0)
    raw = pages[(safe // ps).unsqueeze(1), ((safe % ps) * rec).unsqueeze(1) + lanes]
    out = {
        "row_bytes": raw.tolist() if layer.layer_id == 0 else None,
        "page_size": ps,
        "slots": slots.tolist(),
        "row_sums": sums(slots),
        "window_first": int(window[0].item()),
        "window_blocks": blocks.tolist(),
        "window_sums": sums(window_slots),
        "max_query_len": int(getattr(swa, "max_query_len", -1)),
        "num_decode_tokens": int(getattr(swa, "num_decode_tokens", -1)),
        "is_decode": bool(swa.is_decode),
    }
    for name in ("cache_lengths", "live_counts", "request_positions", "positions", "query_start_loc", "swa_replay_start"):
        value = getattr(swa, name, None)
        if isinstance(value, torch.Tensor):
            out[name] = value[: max(n, 2)].tolist()
    return out


def _patch_runner(module):
    cls = module.GPUModelRunner
    original = cls.prepare_attn

    def prepare_attn(self, input_batch, *args, **kwargs):
        result = original(self, input_batch, *args, **kwargs)
        _on_prepare(input_batch)
        return result

    cls.prepare_attn = prepare_attn


def _patch_attention(module):
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    cls = module.DeepseekV4Attention
    inner = cls.forward_mqa.__wrapped__

    def forward_mqa(self, q, kv, positions, output, **kwargs):
        before = _before_write(self, kv, positions)
        if before is not None:
            # The front already wrote the records and rotated kv.
            before["rotated"] = True
            _after_write(self, before)
        result = inner(self, q, kv, positions, output, **kwargs)
        _on_layer(self, positions, result if result is not None else output)
        return result

    cls.forward_mqa = eager_break_during_capture(forward_mqa)
    write_inner = cls._cache_context_kv.__wrapped__

    def _cache_context_kv(self, kv, positions):
        before = _before_write(self, kv, positions)
        result = write_inner(self, kv, positions)
        if before is not None:
            _after_write(self, before)
        return result

    cls._cache_context_kv = eager_break_during_capture(_cache_context_kv)
    print("spark_layerdump: forward_mqa and _cache_context_kv wrapped", file=sys.stderr, flush=True)


TARGETS = {
    "vllm.v1.worker.gpu.model_runner": _patch_runner,
    "spark_ds41.model.attention": _patch_attention,
}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = TARGETS.get(name)
        if patch is None:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            if len(TARGETS) > 1:
                sys.meta_path.insert(0, self)
        TARGETS.pop(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


if ENABLED:
    sys.meta_path.insert(0, _Finder())
