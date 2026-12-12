"""Debug only: the first layer whose activations go non-finite, on every TP rank.

Loaded by ``zz_spark_nanwatch.pth`` in every Python process of the container; it does
nothing unless ``SPARK_NANWATCH=1``. For the nan-origin experiment only.

The target model runs uncompiled; FULL decode graphs record its Python forward at
capture. Every hook here is capture-safe: fixed-shape torch ops on buffers allocated
before capture, no synchronization and no branch on a device value, so the recorded
graph checks every replay.

- ``DeepseekV4DecoderLayer.forward``, ``TileKernelsMHC.pre``,
  ``DeepseekV4Attention.forward`` and ``DeepseekV4MoE.forward`` record, per target
  layer, each row's max-abs value at five checkpoints: the residual streams mHC pre
  hands the attention sublayer (the layer's input), the attention output, the MoE
  input and output, and the residual the layer returns. ``DeepseekV4Model.forward`` adds the embedding (layer 0's input) and
  the model output. A row's max-abs is NaN or Inf when any of its values is.
- Only steps whose rows reach the layers as they are (no sequence-parallel prefill, no
  CED row gather) are checked; draft (DSpark) layers are skipped.
- After each forward one reduction masks the padding rows (row >= the step's token
  count) and, per checkpoint, keeps the first step and row with a non-finite value, the
  number of such steps, the largest finite max-abs seen, and the first step whose
  finite max-abs exceeds ``SPARK_NANWATCH_BIG`` (default 1e7).
- ``GPUModelRunner.prepare_attn`` numbers the steps (host and device alike), writes the
  step's token count, keeps the last 4096 steps' requests, and every
  ``SPARK_NANWATCH_EVERY`` steps (default 256) synchronizes once, writes any new events
  with the requests of their steps to ``/cache/nanwatch/rank<r>.jsonl`` and clears them.

Injection (to prove the watch): with ``SPARK_NANWATCH_INJECT_LAYER=L``, rank
``SPARK_NANWATCH_INJECT_RANK`` (default 0) sets row 0 of layer L's attention output to
NaN in the one step after it finds ``/cache/nanwatch/inject`` (and removes the file).

Deep mode: with ``SPARK_NANWATCH_DEEP=1`` each watched attention layer adds four
checkpoints between its input and its output, in computation order: the q and kv
latents the fused front returns (``_front``: normalized, kv rotated, before the SWA
record is written), q as it enters the attention core (``forward_mqa``) and the core's
output before ``o_proj``. The step ring then also records ``query_start_loc``.

Cache-write mode: with ``SPARK_NANWATCH_CACHE=1`` the watch also checks, at every forward
of a target layer, sequence-parallel prefill included, what that layer writes to its caches:
the fused Q-A/KV projection's output (``proj``: ``_front``'s input, or ``_sp_front``'s on
this rank's own rows), the compressor's projected values and its normalized latent
(``c_val``, ``c_lat``: the compressed KV), and the index keys (``ikey``). A bad entry is
caught when written, whether or not a decode row ever selects it. Rows past the step's
token count are ignored; a sequence-parallel rank's rows are reported by global row. These
events carry a ``cache`` list beside ``nonfinite``, and the step ring records
``query_start_loc``.

Containment (for releases before candidate-82): with ``SPARK_NANWATCH_CONTAIN=1`` the
scheduler's quarantine stores its error as ``RequestError(code="numerical_corruption")``
instead of a plain string, as candidate-82's ``3463700407d`` does, so the API server
survives a quarantine and the workers go on to write the watch's record of it. It changes
only what happens after a quarantine, not the arithmetic that leads to one.

Poison mode: with ``SPARK_NANWATCH_POISON=1`` (and ``VLLM_KV_CACHE_POISON=1``, which fills
every newly allocated cache block with 0xFFFFFFFF through ``fill_kv_blocks``) the inputs
the attention core reads are filled before their producers write them, with values that
lead any read of an unwritten entry to the null block (block 0, never allocated), which is
poisoned before every step. Every record format reads that block as non-finite, so a read
before the write, or of an entry its producer never writes, turns into a NaN the watch
finds, where stale values would have passed unseen:

- the decode metadata (``_write_decode_metadata``): SWA slots 0 (the null block), window
  and top-k lengths at their full widths, and the main page table 0 (the null block; the
  metadata kernel writes only a row's live columns and maps block 0 itself to -1);
- the top-k (``_index_chunk``'s ``output_indices``, and the receive buffer of the eager
  asynchronous top-k gather): ``1 << 30``, a position no row reaches, which the sparse MLA
  clamps to the page table's last column, which no row below ~1M tokens writes;
- the decode schedule's ``Partial`` and ``PartialStats`` at the layers in
  ``SPARK_NANWATCH_POISON_SCRATCH`` (default 20): NaN.

With ``SPARK_NANWATCH_POISON_FRESH=0`` only the null block is filled: newly allocated
blocks keep a freed block's old records, as in production, so only the buffer fills act.

With ``SPARK_NANWATCH_NO_OVERLAP=1`` decode runs without the aux-stream overlap
(``_can_overlap_decode`` returns False): the index query, q RoPE and the decode metadata run
in order on the main stream.

With ``SPARK_NANWATCH_NO_SPLIT=1`` decode never splits the top-k selection across the TP
ranks (``_decode_index_split`` returns None outside sequence-parallel prefill): every rank
scores and selects every row, and the selected positions are not gathered.

With ``SPARK_NANWATCH_TOPK_NCCL=1`` the split stays, but its synchronous top-k gather
(``SPRows.gather`` of an int32 [rows, 512] tensor, the one a captured decode step uses) goes
through the TP group's PyNCCL communicator instead of the device communicator's
``all_gather`` (SparkNet's one-shot RoCE all-gather). Under poison its receive buffer is
filled with the poison position first, on the same stream.

With ``SPARK_NANWATCH_CHECK_TOPK=1`` (poison or not) every synchronous top-k gather of a
split decode step is checked twice against a second gather of the same shard through
PyNCCL: right after the gather (slot ``L<n>.gather``: the device communicator's result,
which the step keeps using, against PyNCCL's), and at each layer's sparse attention
(``L<n>.core``: the indexed positions the core is about to read against the reference of
the last gather in the forward). A mismatching live row is counted in the graph; an event
record lists the first step, row, column, both values and the row's differing entries.

Each fill runs on its producer's stream just before the producer, never between producer
and consumer. Not poisoned: q (allocated inside the projection), the positions and slot
maps the step's builders write, and the synchronous top-k all-gather's receive buffer.
"""

import collections
import importlib.abc
import importlib.util
import json
import os
import sys
import time

ENABLED = os.environ.get("SPARK_NANWATCH") == "1"
OUT_DIR = "/cache/nanwatch"
EVERY = max(1, int(os.environ.get("SPARK_NANWATCH_EVERY", "256")))
BIG = float(os.environ.get("SPARK_NANWATCH_BIG", "1e7"))
MAX_ROWS = int(os.environ.get("SPARK_NANWATCH_ROWS", "16448"))
INJECT_LAYER = int(os.environ.get("SPARK_NANWATCH_INJECT_LAYER", "-1"))
INJECT_RANK = int(os.environ.get("SPARK_NANWATCH_INJECT_RANK", "0"))
INJECT_FILE = os.path.join(OUT_DIR, "inject")
CONTAIN = os.environ.get("SPARK_NANWATCH_CONTAIN") == "1"
DEEP = os.environ.get("SPARK_NANWATCH_DEEP") == "1"
CACHE = os.environ.get("SPARK_NANWATCH_CACHE") == "1"
CACHE_ROWS = int(os.environ.get("SPARK_NANWATCH_CACHE_ROWS", "65536"))
POISON = os.environ.get("SPARK_NANWATCH_POISON") == "1"
# With 0, newly allocated blocks are left as production leaves them (neither zeroed nor
# poisoned); the null block is still poisoned before every step.
POISON_FRESH = os.environ.get("SPARK_NANWATCH_POISON_FRESH", "1") != "0"
# Decode without the aux-stream overlap: the index query, q RoPE and decode metadata run
# in order on the main stream.
NO_OVERLAP = os.environ.get("SPARK_NANWATCH_NO_OVERLAP") == "1"
# Decode without the top-k split across ranks: every rank selects every row.
NO_SPLIT = os.environ.get("SPARK_NANWATCH_NO_SPLIT") == "1"
# The split's synchronous top-k gather through PyNCCL instead of SparkNet's RoCE all-gather.
TOPK_NCCL = os.environ.get("SPARK_NANWATCH_TOPK_NCCL") == "1"
# Check each split top-k gather against a PyNCCL gather of the same shard.
CHECK_TOPK = os.environ.get("SPARK_NANWATCH_CHECK_TOPK") == "1"
# A logical indexed position no row reaches: its page clamps to the page table's last
# column, which no row shorter than the table's 4,096 pages writes.
POISON_TOPK = 1 << 30
POISON_SCRATCH_LAYERS = frozenset(
    int(v) for v in os.environ.get("SPARK_NANWATCH_POISON_SCRATCH", "20").split(",") if v.strip()
)

MAX_LAYERS = 64
KINDS = (
    ("pre_res", "q_lat", "kv_lat", "q", "core", "attn_out", "ffn_in", "ffn_out", "out_res")
    if DEEP
    else ("pre_res", "attn_out", "ffn_in", "ffn_out", "out_res")
)
KIND = {name: i for i, name in enumerate(KINDS)}


def slot(layer, kind):
    return layer * len(KINDS) + KIND[kind]

CKINDS = ("proj", "c_val", "c_lat", "ikey")
CKIND = {name: i for i, name in enumerate(CKINDS)}
CSLOTS = MAX_LAYERS * len(CKINDS)


def cslot(layer, kind):
    return layer * len(CKINDS) + CKIND[kind]


def cslot_name(s):
    return f"L{s // len(CKINDS)}.{CKINDS[s % len(CKINDS)]}"


KKINDS = ("gather", "core")
KSLOTS = MAX_LAYERS * len(KKINDS)


def kslot(layer, kind):
    return layer * len(KKINDS) + KKINDS.index(kind)


def kslot_name(s):
    return f"L{s // len(KKINDS)}.{KKINDS[s % len(KKINDS)]}"


EMBED = MAX_LAYERS * len(KINDS)
FINAL = EMBED + 1
SLOTS = FINAL + 1

STATE = {
    "t": None,  # device tensors, allocated on the first eager forward
    "rank": None,
    "out": None,
    "hstep": 0,
    "inj_on": False,
    "injected": [],
    "skipped": 0,
    "cskipped": 0,
    "failed": False,
    "pfailed": False,
    "poison": [],
    "dumps": 0,
    "ring": collections.deque(maxlen=4096),
    "kref": None,  # (layer, reference top-k) of the forward's last checked gather
}
CUR = {"layer": None, "rows": 0, "pre": 0}


def slot_name(slot):
    if slot == EMBED:
        return "embed"
    if slot == FINAL:
        return "final"
    return f"L{slot // len(KINDS)}.{KINDS[slot % len(KINDS)]}"


def _disable(exc):
    STATE["failed"] = True
    print(f"spark_nanwatch: disabled after {exc!r}", file=sys.stderr, flush=True)


def _write(record):
    if STATE["out"] is None:
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, f"rank{STATE['rank']}.jsonl")
        STATE["out"] = open(path, "a", buffering=1)
    STATE["out"].write(json.dumps(record) + "\n")


# Keep bounded device-side histories through the existing dump interval.
# Read after attention so the probe cannot introduce a new producer/consumer
# fence immediately before the suspect kernel.
TRACE = os.environ.get("SPARK_NANWATCH_TRACE") == "1"
TRACE_ROWS = 224
TRACE_LAYERS = (0, 2, 20)


def _trace_alloc(tt, device):
    import torch

    def ring(width):
        return torch.zeros((EVERY + 1, TRACE_ROWS, width), device=device, dtype=torch.int32)

    tt["result"] = torch.zeros((EVERY + 1, 16, 71), device=device, dtype=torch.int32)
    tt["batch"] = ring(4)
    tt["read"] = {layer: ring(260 + (1536 if layer else 0)) for layer in TRACE_LAYERS}
    tt["trace_slot"] = torch.zeros(1, device=device, dtype=torch.long)


def _trace_prepare(tt, batch, step, record):
    n, nr = int(batch.num_tokens), int(batch.num_reqs)
    slot_id = step % (EVERY + 1)
    tt["trace_slot"].fill_(slot_id)
    if n > TRACE_ROWS or nr >= TRACE_ROWS:
        return
    record["trace_slot"] = slot_id
    target = tt["batch"][slot_id]
    target[:n, 0].copy_(batch.input_ids[:n])
    target[:n, 1].copy_(batch.positions[:n])
    target[:n, 2].copy_(batch.is_padding[:n])
    target[:nr + 1, 3].copy_(batch.query_start_loc[:nr + 1])


def _trace_results(module):
    cls = module.GPUModelRunner
    post = cls.postprocess_sampled

    def postprocess(self, idx_mapping, sampled_tokens, num_sampled, num_rejected, *args, **kw):
        tt = STATE["t"]
        n = idx_mapping.shape[0]
        if tt and STATE["hstep"] and n <= 16 and not STATE["failed"]:
            try:
                i = STATE["hstep"] % (EVERY + 1)
                row = tt["result"][i, :n]
                row[:, 0].copy_(num_sampled[:n])
                row[:, 1].copy_(num_rejected[:n])
                width = min(sampled_tokens.shape[1], 32)
                row[:, 2:2+width].copy_(sampled_tokens[:n, :width])
                row[:, 34].copy_(tt["step"].expand(n))
            except Exception as exc:
                _disable(exc)
        return post(self, idx_mapping, sampled_tokens, num_sampled, num_rejected, *args, **kw)

    cls.postprocess_sampled = postprocess


def _trace_proposals(module):
    cls = module.CopyDrafter
    propose = cls.propose

    def proposals(self, idx_mapping, *args, **kw):
        result = propose(self, idx_mapping, *args, **kw)
        tt = STATE["t"]
        n = idx_mapping.shape[0]
        if tt and STATE["hstep"] and n <= 16 and not STATE["failed"]:
            try:
                i = STATE["hstep"] % (EVERY + 1)
                row = tt["result"][i, :n]
                row[:, 35:38].copy_(self.chosen[:n, :3])
                row[:, 38].copy_(self.int_state[idx_mapping.long(), 1])
                drafts = result[0]
                row[:, 39:39+drafts.shape[1]].copy_(drafts)
                row[:, 70].copy_(tt["step"].expand(n))
            except Exception as exc:
                _disable(exc)
        return result

    cls.propose = proposals


def _trace_history(tt):
    # _dump is called at prepare, before this forward. Include the previous
    # EVERY steps, including the step that was being prepared at the last dump.
    batch = tt["batch"].cpu()
    results = tt["result"].cpu()
    records = []
    end = STATE["hstep"]
    for r in list(STATE["ring"])[-EVERY-1:-1]:
        step = r["step"]
        n, nr = r["tokens"], len(r["reqs"])
        if step >= end or "trace_slot" not in r or nr > 16:
            continue
        i = r["trace_slot"]
        data = results[i, :nr].tolist()
        samples = [v[:2+v[0]] if v[34] == step else None for v in data]
        proposals = [v[35:70] if v[70] == step else None for v in data]
        records.append(dict(step=step, reqs=r["reqs"], inputs=batch[i, :n, :3].tolist(),
                            starts=batch[i, :nr+1, 3].tolist(), samples=samples,
                            proposals=proposals))
    _write(dict(kind="history", rank=STATE["rank"], hstep=end, records=records))


def _trace_scale(cache, slots, size, offset):
    # First scale byte. All-ones KV poison is 255 in both formats.
    page = cache.shape[1] // size
    physical = slots.long().clamp(0, cache.shape[0] * page - 1)
    return cache[physical // page, physical % page * size + offset].int()


def _trace_attention(module):
    import torch

    cls = module.DeepseekV41TileLangAttention
    attend = cls._attend

    def wrapper(self, mode, q, output, *, scratch, positions, **ix):
        result = attend(self, mode, q, output, scratch=scratch, positions=positions, **ix)
        layer = getattr(self, "layer_id", None)
        tt = STATE["t"]
        n = q.shape[0]
        if (tt is None or STATE["failed"] or mode != "decode" or layer not in TRACE_LAYERS
                or getattr(self, "is_draft", False) or n > TRACE_ROWS):
            return result
        try:
            swa = ix["swa_indices"]
            assert swa.shape[1] == 128
            fields = [
                tt["step"].int().expand(n, 1), positions[:n].int().reshape(n, 1),
                ix["swa_lengths"][:n, None], swa,
                _trace_scale(self.swa_cache_layer.kv_cache, swa, 528, 512),
            ]
            if layer:
                ids = ix["indexed_indices"]
                pages = ix["indexed_page_table"]
                page = self._main_page
                col = (ids.clamp_min(0) // page).clamp_max(pages.shape[1] - 1)
                slots = pages.gather(1, col.long()) * page + ids % page
                fields.extend([ix["indexed_lengths"][:n, None], ids, slots,
                               _trace_scale(self._owner().kv_cache, slots, 288, 256)])
            else:
                fields.append(ix["swa_lengths"][:n, None])
            sample = torch.cat(fields, dim=1)
            tt["read"][layer][:, :n].index_copy_(0, tt["trace_slot"], sample.unsqueeze(0))
        except Exception as exc:
            _disable(exc)
        return result

    cls._attend = wrapper


def _trace_dump(tt, records):
    for record in records:
        if "trace_slot" not in record:
            continue
        i = record.pop("trace_slot")
        n, nr = record["tokens"], len(record["reqs"])
        batch = tt["batch"][i].cpu()
        record["gpu_qsl"] = batch[:nr + 1, 3].tolist()
        record["inputs"] = batch[:n, :3].tolist()
        record["reads"] = {}
        for layer, history in tt["read"].items():
            data = history[i, :n].cpu()
            if not (data[:, 0] == record["step"]).all():
                continue
            record["reads"][layer] = data[:, 1:].tolist()


def _ensure(device):
    """Allocate the state on the first eager call; never inside a capture."""
    import torch

    if STATE["t"] is not None or STATE["failed"]:
        return STATE["t"] is not None
    if torch.cuda.is_current_stream_capturing():
        return False
    i64 = dict(dtype=torch.int64, device=device)
    STATE["t"] = {
        "buf": torch.zeros((SLOTS, MAX_ROWS), dtype=torch.float32, device=device),
        "ar": torch.arange(MAX_ROWS, **i64),
        "step": torch.zeros((), **i64),
        "nt": torch.zeros((), **i64),
        "inj": torch.zeros((), **i64),
        "nan": torch.tensor(float("nan"), dtype=torch.float32, device=device),
        "first": torch.zeros(SLOTS, **i64),
        "row": torch.zeros(SLOTS, **i64),
        "count": torch.zeros(SLOTS, **i64),
        "maxmag": torch.zeros(SLOTS, dtype=torch.float32, device=device),
        "big": torch.zeros(SLOTS, **i64),
        "bigrow": torch.zeros(SLOTS, **i64),
        "fwd": torch.zeros((), **i64),
    }
    if TRACE:
        _trace_alloc(STATE["t"], device)
    if CACHE:
        STATE["t"].update({
            "car": torch.arange(CACHE_ROWS, **i64),
            "cfirst": torch.zeros(CSLOTS, **i64),
            "crow": torch.zeros(CSLOTS, **i64),
            "ccount": torch.zeros(CSLOTS, **i64),
            "cmax": torch.zeros(CSLOTS, dtype=torch.float32, device=device),
        })
    if CHECK_TOPK:
        STATE["t"].update({
            "kar": torch.arange(CACHE_ROWS, **i64),
            "kfirst": torch.zeros(KSLOTS, **i64),
            "krow": torch.zeros(KSLOTS, **i64),
            "kval": torch.zeros((KSLOTS, 4), **i64),
            "kcount": torch.zeros(KSLOTS, **i64),
            "krows": torch.zeros(KSLOTS, **i64),
            "kchecks": torch.zeros(KSLOTS, **i64),
        })
    STATE["rank"] = (
        torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    )
    _write({"kind": "start", "check_topk": CHECK_TOPK, "rank": STATE["rank"], "time": time.time(),
            "every": EVERY, "big": BIG, "inject_layer": INJECT_LAYER,
            "inject_rank": INJECT_RANK, "max_rows": MAX_ROWS,
            "poison": {
                "enabled": POISON,
                "kv_cache_poison": os.environ.get("VLLM_KV_CACHE_POISON"),
                "topk": POISON_TOPK,
                "scratch_layers": sorted(POISON_SCRATCH_LAYERS),
                "fresh_blocks": POISON_FRESH,
                "no_overlap": NO_OVERLAP,
                "no_split": NO_SPLIT,
                "topk_nccl": TOPK_NCCL,
                "patched": list(STATE["poison"]),
            } if POISON else None})
    return True


def _check(slot, t, rows):
    import torch

    tt = STATE["t"]
    if tt is None or not isinstance(t, torch.Tensor) or t.dim() == 0 or t.numel() == 0:
        return
    if t.shape[0] != rows or rows == 0 or rows > MAX_ROWS:
        STATE["skipped"] += 1
        return
    m = torch.linalg.vector_norm(
        t.reshape(rows, -1), ord=float("inf"), dim=1, dtype=torch.float32
    )
    dst = tt["buf"][slot, :rows]
    torch.maximum(dst, m, out=dst)


def _check_cache(cs, t, nrows, row0=0, masked=True):
    """Record a cache write's first non-finite row (global row ``row0`` + i). With
    ``masked``, rows at or past the step's token count (graph padding) are ignored."""
    import torch

    tt = STATE["t"]
    if tt is None or "cfirst" not in tt or not isinstance(t, torch.Tensor):
        return
    if nrows <= 0 or t.dim() == 0 or t.shape[0] < nrows or t.numel() == 0:
        return
    if nrows > CACHE_ROWS:
        STATE["cskipped"] += 1
        return
    m = torch.linalg.vector_norm(
        t[:nrows].reshape(nrows, -1), ord=float("inf"), dim=1, dtype=torch.float32
    )
    fin = torch.isfinite(m)
    bad = ~fin
    if masked:
        live = tt["car"][:nrows] < tt["nt"]
        bad = bad & live
        fin = fin & live
    anybad = bad.any()
    first = tt["cfirst"][cs : cs + 1]
    newly = anybad & (first == 0)
    first.copy_(torch.where(newly, tt["step"], first))
    row = tt["crow"][cs : cs + 1]
    row.copy_(torch.where(newly, bad.to(torch.int32).argmax().to(torch.int64) + row0, row))
    tt["ccount"][cs : cs + 1].add_(anybad.to(torch.int64))
    peak = torch.where(fin, m, 0.0).amax().reshape(1)
    cmax = tt["cmax"][cs : cs + 1]
    torch.maximum(cmax, peak, out=cmax)


def _check_topk(ks, got, ref, nrows):
    """Count the live rows of ``got`` that differ from ``ref`` in slot ``ks``; on the
    slot's first mismatch keep the step, row, first differing column, both values there
    and the row's number of differing entries."""
    import torch

    tt = STATE["t"]
    if tt is None or "kfirst" not in tt or nrows <= 0:
        return
    if nrows > CACHE_ROWS:
        STATE["cskipped"] += 1
        return
    g = got[:nrows].to(torch.int64)
    r = ref[:nrows].to(torch.int64)
    diff = g != r
    rowbad = diff.any(dim=1) & (tt["kar"][:nrows] < tt["nt"])
    anybad = rowbad.any()
    first = tt["kfirst"][ks : ks + 1]
    newly = anybad & (first == 0)
    first.copy_(torch.where(newly, tt["step"], first))
    row = rowbad.to(torch.int32).argmax().to(torch.int64)
    tt["krow"][ks : ks + 1].copy_(torch.where(newly, row, tt["krow"][ks : ks + 1]))
    rdiff = diff.index_select(0, row.reshape(1))[0]
    col = rdiff.to(torch.int32).argmax().to(torch.int64)
    vals = torch.stack([
        col,
        g.index_select(0, row.reshape(1))[0].gather(0, col.reshape(1))[0],
        r.index_select(0, row.reshape(1))[0].gather(0, col.reshape(1))[0],
        rdiff.sum(),
    ])
    kval = tt["kval"][ks]
    kval.copy_(torch.where(newly, vals, kval))
    tt["kcount"][ks : ks + 1].add_(anybad.to(torch.int64))
    tt["krows"][ks : ks + 1].add_(rowbad.sum())
    tt["kchecks"][ks : ks + 1].add_(1)


def _reduce(rows):
    import torch

    tt = STATE["t"]
    if tt is None or rows == 0 or rows > MAX_ROWS:
        return
    m = tt["buf"][:, :rows]
    valid = tt["ar"][:rows] < tt["nt"]
    fin = torch.isfinite(m)
    nonfin = (~fin) & valid
    anybad = nonfin.any(dim=1)
    newly = anybad & (tt["first"] == 0)
    tt["first"].copy_(torch.where(newly, tt["step"], tt["first"]))
    tt["row"].copy_(
        torch.where(newly, nonfin.to(torch.int32).argmax(dim=1).to(torch.int64), tt["row"])
    )
    tt["count"].add_(anybad.to(torch.int64))
    finite = torch.where(fin & valid, m, 0.0)
    mags = finite.amax(dim=1)
    torch.maximum(tt["maxmag"], mags, out=tt["maxmag"])
    bigrows = finite > BIG
    newbig = bigrows.any(dim=1) & (tt["big"] == 0)
    tt["big"].copy_(torch.where(newbig, tt["step"], tt["big"]))
    tt["bigrow"].copy_(
        torch.where(newbig, bigrows.to(torch.int32).argmax(dim=1).to(torch.int64), tt["bigrow"])
    )
    tt["fwd"].add_(1)


def _dump():
    import torch

    tt = STATE["t"]
    torch.cuda.synchronize()
    if TRACE:
        _trace_history(tt)
    first = tt["first"].cpu().tolist()
    big = tt["big"].cpu().tolist()
    cfirst = tt["cfirst"].cpu().tolist() if "cfirst" in tt else []
    kfirst = tt["kfirst"].cpu().tolist() if "kfirst" in tt else []
    STATE["dumps"] += 1
    if any(first) or any(big) or any(cfirst) or any(kfirst):
        row = tt["row"].cpu().tolist()
        bigrow = tt["bigrow"].cpu().tolist()
        count = tt["count"].cpu().tolist()
        maxmag = tt["maxmag"].cpu().tolist()
        events = sorted(
            (first[s], s) for s in range(SLOTS) if first[s]
        )
        bigs = sorted((big[s], s) for s in range(SLOTS) if big[s])
        cevents = sorted((cfirst[s], s) for s in range(len(cfirst)) if cfirst[s])
        crow = tt["crow"].cpu().tolist() if cevents else []
        ccount = tt["ccount"].cpu().tolist() if cevents else []
        kevents = sorted((kfirst[s], s) for s in range(len(kfirst)) if kfirst[s])
        krow = tt["krow"].cpu().tolist() if kevents else []
        kval = tt["kval"].cpu().tolist() if kevents else []
        kcount = tt["kcount"].cpu().tolist() if kevents else []
        steps = (
            {f for f, _ in events} | {b for b, _ in bigs} | {f for f, _ in cevents}
            | {f for f, _ in kevents}
        )
        ring = [dict(e) for e in STATE["ring"] if e["step"] in steps]
        if TRACE:
            _trace_dump(tt, ring)
        _write({
            "kind": "event",
            "rank": STATE["rank"],
            "time": time.time(),
            "hstep": STATE["hstep"],
            "nonfinite": [
                {"slot": slot_name(s), "step": f, "row": row[s], "steps_so_far": count[s]}
                for f, s in events
            ],
            "big": [
                {"slot": slot_name(s), "step": b, "row": bigrow[s], "maxmag": maxmag[s]}
                for b, s in bigs
            ],
            "cache": [
                {"slot": cslot_name(s), "step": f, "row": crow[s], "steps_so_far": ccount[s]}
                for f, s in cevents
            ],
            "topk": [
                {"slot": kslot_name(s), "step": f, "row": krow[s], "col": kval[s][0],
                 "got": kval[s][1], "ref": kval[s][2], "ndiff": kval[s][3],
                 "steps_so_far": kcount[s]}
                for f, s in kevents
            ],
            "requests": ring,
            "injected": STATE["injected"][-4:],
        })
        if "kfirst" in tt:
            tt["kfirst"].zero_()
            tt["krow"].zero_()
        if "cfirst" in tt:
            tt["cfirst"].zero_()
            tt["crow"].zero_()
        tt["first"].zero_()
        tt["row"].zero_()
        tt["big"].zero_()
        tt["bigrow"].zero_()
    if STATE["dumps"] % 16 == 1:
        maxmag = tt["maxmag"].cpu().tolist()
        layers = {}
        for s in range(EMBED):
            if maxmag[s]:
                layers.setdefault(s // len(KINDS), []).append(round(maxmag[s], 3))
        beat = {
            "kind": "beat",
            "rank": STATE["rank"],
            "time": time.time(),
            "hstep": STATE["hstep"],
            "forwards": int(tt["fwd"].item()),
            "skipped": STATE["skipped"],
            "nonfinite_steps": {
                slot_name(s): c for s, c in enumerate(tt["count"].cpu().tolist()) if c
            },
            "maxmag": {
                "embed": round(maxmag[EMBED], 3),
                "final": round(maxmag[FINAL], 3),
                "layers": layers,
            },
        }
        if "cfirst" in tt:
            cmax = tt["cmax"].cpu().tolist()
            cl = {}
            for s in range(CSLOTS):
                if cmax[s]:
                    cl.setdefault(s // len(CKINDS), {})[CKINDS[s % len(CKINDS)]] = round(cmax[s], 3)
            beat["cache_skipped"] = STATE["cskipped"]
            beat["cache_nonfinite_steps"] = {
                cslot_name(s): c for s, c in enumerate(tt["ccount"].cpu().tolist()) if c
            }
            beat["cache_maxmag"] = cl
        if "kfirst" in tt:
            checks = tt["kchecks"].cpu().tolist()
            beat["topk_checks"] = {kslot_name(s): c for s, c in enumerate(checks) if c}
            beat["topk_mismatch_steps"] = {
                kslot_name(s): c for s, c in enumerate(tt["kcount"].cpu().tolist()) if c
            }
            beat["topk_mismatch_rows"] = {
                kslot_name(s): c for s, c in enumerate(tt["krows"].cpu().tolist()) if c
            }
        _write(beat)


def _on_prepare(input_batch):
    tt = STATE["t"]
    if tt is None or STATE["failed"]:
        return
    try:
        STATE["hstep"] += 1
        step = STATE["hstep"]
        tt["step"].fill_(step)
        tt["nt"].fill_(int(input_batch.num_tokens))
        inject = (
            INJECT_LAYER >= 0
            and STATE["rank"] == INJECT_RANK
            and os.path.exists(INJECT_FILE)
        )
        if inject:
            os.remove(INJECT_FILE)
            STATE["injected"].append(step)
            print(f"spark_nanwatch: injecting at step {step}", file=sys.stderr, flush=True)
        if inject or STATE["inj_on"]:
            tt["inj"].fill_(1 if inject else 0)
            STATE["inj_on"] = inject
        STATE["ring"].append({
            "step": step,
            "tokens": int(input_batch.num_tokens),
            "padded": int(input_batch.num_tokens_after_padding),
            "reqs": list(input_batch.req_ids),
            "scheduled": [int(v) for v in input_batch.num_scheduled_tokens[: input_batch.num_reqs]],
            "computed": [int(v) for v in input_batch.num_computed_tokens_np[: input_batch.num_reqs]],
        })
        if DEEP or CACHE:
            STATE["ring"][-1]["qsl"] = [
                int(v) for v in input_batch.query_start_loc_np[: input_batch.num_reqs + 1]
            ]
        if TRACE:
            _trace_prepare(tt, input_batch, step, STATE["ring"][-1])
        if step % EVERY == 0:
            _dump()
    except Exception as exc:  # debug hook: never break the step
        _disable(exc)


def _patch_runner(module):
    cls = module.GPUModelRunner
    original = cls.prepare_attn

    def prepare_attn(self, input_batch, *args, **kwargs):
        if POISON:
            _poison_null_block(self)
        result = original(self, input_batch, *args, **kwargs)
        _on_prepare(input_batch)
        return result

    cls.prepare_attn = prepare_attn


def _patch_model(module):
    model_cls = module.DeepseekV4Model
    model_forward = model_cls.forward

    def model_wrapper(self, input_ids, positions, *args, **kwargs):
        rows = int(positions.shape[-1]) if positions is not None else 0
        armed = False
        STATE["kref"] = None
        if not STATE["failed"] and rows and positions.is_cuda:
            try:
                armed = _ensure(positions.device)
                if armed and rows <= MAX_ROWS:
                    STATE["t"]["buf"][:, :rows].zero_()
            except Exception as exc:
                _disable(exc)
                armed = False
        out = model_forward(self, input_ids, positions, *args, **kwargs)
        if armed and not STATE["failed"]:
            try:
                hidden = out[0] if isinstance(out, tuple) else out
                _check(FINAL, hidden, rows)
                _reduce(rows)
            except Exception as exc:
                _disable(exc)
        return out

    model_cls.forward = model_wrapper

    layer_cls = module.DeepseekV4DecoderLayer
    layer_forward = layer_cls.forward

    def layer_wrapper(self, x, positions, *args, **kwargs):
        attn = getattr(self, "attn", None)
        layer = getattr(attn, "layer_id", None)
        # forward(x, positions, input_ids, pre_mix, post_mix, res_mix, residual,
        #         engram_hashes, engram_mask, ced_indices, sp_rows, *, ...)
        ced = kwargs.get("ced_indices", args[7] if len(args) > 7 else None)
        sp_rows = kwargs.get("sp_rows", args[8] if len(args) > 8 else None)
        watch = (
            STATE["t"] is not None
            and not STATE["failed"]
            and layer is not None
            and layer < MAX_LAYERS
            and not getattr(attn, "is_draft", False)
            and sp_rows is None
            and ced is None
            and not kwargs.get("encoder_only", False)
        )
        if not watch:
            return layer_forward(self, x, positions, *args, **kwargs)
        rows = int(positions.shape[-1])
        try:
            if layer == 0:
                carry = x if isinstance(x, list) else None
                first_x = carry[-1] if carry else x
                residual = carry[0] if carry else kwargs.get(
                    "residual", args[4] if len(args) > 4 else None
                )
                if residual is None:
                    _check(EMBED, first_x, rows)
        except Exception as exc:
            _disable(exc)
        CUR["layer"], CUR["rows"], CUR["pre"] = layer, rows, 0
        try:
            out = layer_forward(self, x, positions, *args, **kwargs)
        finally:
            CUR["layer"] = None
        if not STATE["failed"] and isinstance(out, tuple) and len(out) > 1:
            try:
                _check(slot(layer, "out_res"), out[1], rows)
            except Exception as exc:
                _disable(exc)
        return out

    layer_cls.forward = layer_wrapper
    print("spark_nanwatch: model and decoder layers wrapped", file=sys.stderr, flush=True)


def _patch_attention(module):
    cls = module.DeepseekV4Attention
    forward = cls.forward

    def wrapper(self, positions, hidden_states, *args, **kwargs):
        layer = CUR["layer"]
        mine = layer is not None and getattr(self, "layer_id", None) == layer
        # Not hidden_states: with write_bf16=False (layers without a compressor or
        # indexer) mHC pre writes only the MXFP8 copy, so the BF16 input is unwritten.
        out = forward(self, positions, hidden_states, *args, **kwargs)
        if mine and not STATE["failed"]:
            try:
                import torch

                if (
                    layer == INJECT_LAYER
                    and STATE["rank"] == INJECT_RANK
                    and isinstance(out, torch.Tensor)
                    and out.shape[0] > 0
                ):
                    head = out[:1]
                    head.copy_(torch.where(STATE["t"]["inj"] > 0, STATE["t"]["nan"], head))
                _check(slot(layer, "attn_out"), out, CUR["rows"])
            except Exception as exc:
                _disable(exc)
        return out

    cls.forward = wrapper
    print("spark_nanwatch: attention wrapped", file=sys.stderr, flush=True)
    if not (DEEP or CACHE):
        return

    def _mine(self):
        layer = CUR["layer"]
        if layer is None or STATE["failed"] or getattr(self, "layer_id", None) != layer:
            return None
        return layer

    def _cache_layer(self):
        if not CACHE or STATE["failed"] or STATE["t"] is None or getattr(self, "is_draft", False):
            return None
        layer = getattr(self, "layer_id", None)
        return layer if layer is not None and layer < MAX_LAYERS else None

    front = cls._front

    def front_wrapper(self, qr_kv, positions, *args, **kwargs):
        cl = _cache_layer(self)
        if cl is not None:
            try:
                _check_cache(cslot(cl, "proj"), qr_kv, int(qr_kv.shape[0]))
            except Exception as exc:
                _disable(exc)
        out = front(self, qr_kv, positions, *args, **kwargs)
        layer = _mine(self) if DEEP else None
        if layer is not None and out is not None:
            try:
                _check(slot(layer, "q_lat"), out[0], CUR["rows"])
                _check(slot(layer, "kv_lat"), out[1], CUR["rows"])
            except Exception as exc:
                _disable(exc)
        return out

    cls._front = front_wrapper
    if CACHE:
        sp_front = cls._sp_front

        def sp_front_wrapper(self, sp_rows, hidden_states, qr_kv, positions, *args, **kwargs):
            cl = _cache_layer(self)
            if cl is not None:
                try:
                    real = int(getattr(sp_rows, "real_rows", qr_kv.shape[0]))
                    start = int(getattr(sp_rows, "start", 0))
                    _check_cache(cslot(cl, "proj"), qr_kv, real, row0=start, masked=False)
                except Exception as exc:
                    _disable(exc)
            return sp_front(self, sp_rows, hidden_states, qr_kv, positions, *args, **kwargs)

        cls._sp_front = sp_front_wrapper
        print("spark_nanwatch: attention front projections checked", file=sys.stderr, flush=True)
    if not DEEP:
        return
    mqa = cls.forward_mqa

    def mqa_wrapper(self, q, kv, positions, output, *args, **kwargs):
        layer = _mine(self)
        if layer is not None:
            try:
                _check(slot(layer, "q"), q, CUR["rows"])
            except Exception as exc:
                _disable(exc)
        res = mqa(self, q, kv, positions, output, *args, **kwargs)
        if layer is not None and not STATE["failed"]:
            try:
                import torch

                _check(
                    slot(layer, "core"),
                    res if isinstance(res, torch.Tensor) else output,
                    CUR["rows"],
                )
            except Exception as exc:
                _disable(exc)
        return res

    cls.forward_mqa = mqa_wrapper
    print("spark_nanwatch: attention front and core wrapped", file=sys.stderr, flush=True)


def _patch_moe(module):
    cls = module.DeepseekV4MoE
    forward = cls.forward

    def wrapper(self, hidden_states, *args, **kwargs):
        layer = CUR["layer"]
        mine = layer is not None and not kwargs.get("reduce_scatter_rows")
        if mine and not STATE["failed"]:
            try:
                _check(slot(layer, "ffn_in"), hidden_states, CUR["rows"])
            except Exception as exc:
                _disable(exc)
        out = forward(self, hidden_states, *args, **kwargs)
        if mine and not STATE["failed"]:
            try:
                _check(slot(layer, "ffn_out"), out, CUR["rows"])
            except Exception as exc:
                _disable(exc)
        return out

    cls.forward = wrapper
    print("spark_nanwatch: MoE wrapped", file=sys.stderr, flush=True)


def _patch_mhc(module):
    cls = module.TileKernelsMHC
    pre = cls.pre

    def wrapper(self, residual, *args, **kwargs):
        out = pre(self, residual, *args, **kwargs)
        layer = CUR["layer"]
        if layer is not None and not STATE["failed"]:
            CUR["pre"] += 1
            if CUR["pre"] == 1:  # the attention entry; the FFN entry's streams are out_res
                try:
                    # The updated streams come from the main-stream projection kernel;
                    # only the mixes (post, comb, pre) are left pending on the Sinkhorn
                    # side stream, so this read does not race.
                    _check(slot(layer, "pre_res"), out[0], CUR["rows"])
                except Exception as exc:
                    _disable(exc)
        return out

    cls.pre = wrapper
    print("spark_nanwatch: mHC pre wrapped", file=sys.stderr, flush=True)


def _patch_compressor(module):
    import re

    cls = module.DeepseekCompressor
    original = cls._forward_tilelang
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.")

    def layer_of(self):
        if STATE["failed"] or STATE["t"] is None:
            return None
        m = pattern.search(str(getattr(self, "prefix", "")))
        layer = int(m.group(1)) if m else None
        return layer if layer is not None and layer < MAX_LAYERS else None

    def wrapper(self, rows, *args, **kwargs):
        layer = layer_of(self)
        if layer is not None:
            try:
                values = kwargs.get("values")
                _check_cache(
                    cslot(layer, "c_val"), self._values if values is None else values, int(rows)
                )
            except Exception as exc:
                _disable(exc)
        out = original(self, rows, *args, **kwargs)
        if layer is not None and not STATE["failed"]:
            try:
                _check_cache(cslot(layer, "c_lat"), self._latent, int(rows))
            except Exception as exc:
                _disable(exc)
        return out

    cls._forward_tilelang = wrapper
    print("spark_nanwatch: compressor writes checked", file=sys.stderr, flush=True)


def _patch_tl_attention(module):
    cls = module.DeepseekV41TileLangAttention
    original = cls._write_index_keys

    def wrapper(self, key, slot_mapping, positions=None):
        layer = None
        if not STATE["failed"] and STATE["t"] is not None and not getattr(self, "is_draft", False):
            layer = getattr(self, "layer_id", None)
            if layer is not None and layer >= MAX_LAYERS:
                layer = None
        if layer is not None:
            try:
                _check_cache(cslot(layer, "ikey"), key, int(key.shape[0]))
            except Exception as exc:
                _disable(exc)
        return original(self, key, slot_mapping, positions=positions)

    cls._write_index_keys = wrapper
    print("spark_nanwatch: index-key writes checked", file=sys.stderr, flush=True)


def _patch_scheduler(module):
    from vllm.outputs import RequestError

    cls = module.SparkSchedulerMixin
    orig = cls._quarantine_corrupted_sink_outputs

    def wrapper(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        errors = self.grammar_compile_error_reqs
        for req_id, value in list(errors.items()):
            if isinstance(value, str):
                errors[req_id] = RequestError(code="numerical_corruption", message=value)
        return out

    cls._quarantine_corrupted_sink_outputs = wrapper
    print("spark_nanwatch: quarantine stores RequestError", file=sys.stderr, flush=True)


def _poison_off(exc):
    STATE["pfailed"] = True
    print(f"spark_nanwatch: poison disabled after {exc!r}", file=sys.stderr, flush=True)


def _poisoning():
    return POISON and not STATE["pfailed"]


def _poison_note(piece):
    if piece not in STATE["poison"]:
        STATE["poison"].append(piece)
        print(f"spark_nanwatch: poison {piece}", file=sys.stderr, flush=True)


def _poison_null_block(runner):
    """Fill block 0 (the block pool's null block, never allocated to a request) with
    the KV poison word before every step, on the step's stream, outside any capture."""
    if not _poisoning():
        return
    try:
        import torch

        if torch.cuda.is_current_stream_capturing():
            return
        zeroer = getattr(runner, "kv_block_zeroer", None)
        if zeroer is None or getattr(zeroer, "_fill_word", None) is None:
            _poison_note("null-block missing (no poisoning zeroer: VLLM_KV_CACHE_POISON unset?)")
            return
        zeroer.zero_block_ids([0])
        _poison_note("null-block")
    except Exception as exc:  # debug hook: never break the step
        _poison_off(exc)


def _patch_poison_attention(module):
    import torch

    cls = module.DeepseekV4Attention
    write = cls._write_decode_metadata

    def write_wrapper(self, buffers, *args, **kwargs):
        if _poisoning():
            try:
                swa_indices, swa_lengths, top_lengths = buffers[:3]
                swa_indices.fill_(0)
                swa_lengths.fill_(int(swa_indices.shape[-1]))
                top_lengths.fill_(512)
                # The main page table, when the layer has one; an arena passes its
                # scratch after the metadata.
                if len(buffers) > 3 and buffers[3].dtype == torch.int32:
                    buffers[3].fill_(0)
                    _poison_note("page-table")
                _poison_note("decode-metadata")
            except Exception as exc:
                _poison_off(exc)
        return write(self, buffers, *args, **kwargs)

    cls._write_decode_metadata = write_wrapper


def _patch_poison_tl_attention(module):
    cls = module.DeepseekV41TileLangAttention
    index_chunk = cls._index_chunk

    def index_wrapper(self, mode, rows, *args, output_indices, **kwargs):
        if _poisoning():
            try:
                output_indices.fill_(POISON_TOPK)
                _poison_note("topk")
            except Exception as exc:
                _poison_off(exc)
        return index_chunk(self, mode, rows, *args, output_indices=output_indices, **kwargs)

    cls._index_chunk = index_wrapper
    attend = cls._attend

    def attend_wrapper(self, mode, q, output, *, scratch, positions, **indices):
        if (
            scratch
            and _poisoning()
            and getattr(self, "layer_id", None) in POISON_SCRATCH_LAYERS
            and not getattr(self, "is_draft", False)
        ):
            try:
                for t in scratch:
                    if t.is_floating_point():
                        t.fill_(float("nan"))
                _poison_note("decode-scratch")
            except Exception as exc:
                _poison_off(exc)
        return attend(self, mode, q, output, scratch=scratch, positions=positions, **indices)

    cls._attend = attend_wrapper


def _poison_gather_out(out):
    """The top-k's gather receive buffer: [rows, 512] int32."""
    if not _poisoning():
        return
    try:
        import torch

        if out.dtype == torch.int32 and out.dim() == 2 and out.shape[1] == 512:
            out.fill_(POISON_TOPK)
            _poison_note("topk-gather")
    except Exception as exc:
        _poison_off(exc)


def _patch_poison_sp(module):
    """``SPRows._launch_pynccl_gather`` with one added line: the receive buffer is
    poisoned on the main stream after it is allocated, before the gather's ready event."""
    import inspect
    import textwrap

    cls = module.SPRows
    src = textwrap.dedent(inspect.getsource(cls._launch_pynccl_gather))
    anchor = (
        "        out = torch.empty(\n"
        "            (alloc_rows, *inp.shape[1:]), dtype=inp.dtype, device=inp.device\n"
        "        )\n"
    )
    if src.count(anchor) != 1:
        _poison_note("topk-gather NOT patched (source differs)")
        return
    src = src.replace(anchor, anchor + "        _spark_poison_gather_out(out)\n")
    module.__dict__["_spark_poison_gather_out"] = _poison_gather_out
    ns = {}
    exec(compile(src, f"{module.__file__} (nanwatch poison)", "exec"), module.__dict__, ns)
    cls._launch_pynccl_gather = ns["_launch_pynccl_gather"]


def _patch_no_overlap(module):
    cls = module.DeepseekV4Attention

    def no_overlap(self, *args, **kwargs):
        _poison_note("decode aux-stream overlap off")
        return False

    cls._can_overlap_decode = no_overlap


def _patch_no_split(module):
    cls = module.DeepseekV4Attention
    split = cls._decode_index_split

    def no_split(self, swa, sp_rows, rows, metadata):
        if sp_rows is None:
            _poison_note("decode top-k split off")
            return None
        return split(self, swa, sp_rows, rows, metadata)

    cls._decode_index_split = no_split


def _patch_topk_nccl(module):
    cls = module.SPRows
    gather = cls.gather

    def topk_gather(self, x):
        import torch

        if x.dtype == torch.int32 and x.dim() == 2 and x.shape[-1] == 512:
            comm = module._tp_pynccl_comm()
            if comm is not None:
                _poison_note("top-k gather through PyNCCL")
                x = module.materialize(x).contiguous()
                if x.shape[0] != self.local_rows:
                    raise ValueError(
                        f"SP gather expects {self.local_rows} rows, got {x.shape}"
                    )
                out = torch.empty(
                    (self.padded_rows, *x.shape[1:]), dtype=x.dtype, device=x.device
                )
                if POISON:
                    out.fill_(POISON_TOPK)
                comm.all_gather(out, x)
                return out[: self.num_tokens]
        return gather(self, x)

    cls.gather = topk_gather


def _patch_check_gather(module):
    cls = module.SPRows
    gather = cls.gather

    def checked_gather(self, x):
        import torch

        got = gather(self, x)
        layer = CUR["layer"]
        if (
            STATE["failed"]
            or STATE["t"] is None
            or "kfirst" not in STATE["t"]
            or layer is None
            or x.dtype != torch.int32
            or x.dim() != 2
            or x.shape[-1] != 512
        ):
            return got
        try:
            comm = module._tp_pynccl_comm()
            if comm is None:
                return got
            src = module.materialize(x).contiguous()
            ref = torch.empty(
                (self.padded_rows, *src.shape[1:]), dtype=src.dtype, device=src.device
            )
            comm.all_gather(ref, src)
            ref = ref[: self.num_tokens]
            _check_topk(kslot(layer, "gather"), got, ref, min(got.shape[0], ref.shape[0]))
            STATE["kref"] = (layer, ref)
            _poison_note("top-k gather checked against PyNCCL")
        except Exception as exc:
            _disable(exc)
        return got

    cls.gather = checked_gather


def _patch_check_core(module):
    cls = module.DeepseekV41TileLangAttention
    attend = cls._attend

    def checked_attend(self, mode, q, output, *, scratch, positions, **indices):
        indexed = indices.get("indexed_indices")
        kref = STATE["kref"]
        layer = getattr(self, "layer_id", None)
        if (
            indexed is not None
            and kref is not None
            and layer is not None
            and layer < MAX_LAYERS
            and not STATE["failed"]
            and not getattr(self, "is_draft", False)
            and not getattr(self, "is_ced_decoder", False)
        ):
            try:
                ref = kref[1]
                n = min(indexed.shape[0], ref.shape[0])
                _check_topk(kslot(layer, "core"), indexed, ref, n)
                _poison_note("core top-k checked against the reference")
            except Exception as exc:
                _disable(exc)
        return attend(
            self, mode, q, output, scratch=scratch, positions=positions, **indices
        )

    cls._attend = checked_attend


def _patch_poison_zeroer(module):
    """``SPARK_NANWATCH_POISON_FRESH=0``: fill only block 0 (the null block), so newly
    allocated blocks keep their old records as in production."""
    cls = module.KVBlockZeroer
    zero = cls.zero_block_ids

    def zero_wrapper(self, block_ids):
        if list(block_ids) != [0]:
            _poison_note("fresh blocks left unpoisoned")
            return None
        return zero(self, block_ids)

    cls.zero_block_ids = zero_wrapper


def _chain_target(name, patch):
    first = TARGETS.get(name)
    if first is None:
        TARGETS[name] = patch
        return

    def both(module):
        first(module)
        patch(module)

    TARGETS[name] = both


TARGETS = {
    "vllm.v1.worker.gpu.model_runner": _patch_runner,
    "spark_ds41.model.model": _patch_model,
    "spark_ds41.model.attention": _patch_attention,
    "spark_ds41.model.moe": _patch_moe,
    "spark_ds41.tilelang.mhc": _patch_mhc,
}
if CONTAIN:
    TARGETS["spark_ds41.scheduler.mixin"] = _patch_scheduler
if CACHE:
    TARGETS["spark_ds41.model.compressor"] = _patch_compressor
    TARGETS["spark_ds41.tilelang.attention"] = _patch_tl_attention
if POISON:
    _chain_target("spark_ds41.model.attention", _patch_poison_attention)
    _chain_target("spark_ds41.tilelang.attention", _patch_poison_tl_attention)
    _chain_target("spark_ds41.model.sp_prefill", _patch_poison_sp)
    if not POISON_FRESH:
        _chain_target("vllm.v1.worker.utils", _patch_poison_zeroer)
if NO_OVERLAP:
    _chain_target("spark_ds41.model.attention", _patch_no_overlap)
if NO_SPLIT:
    _chain_target("spark_ds41.model.attention", _patch_no_split)
if TOPK_NCCL:
    _chain_target("spark_ds41.model.sp_prefill", _patch_topk_nccl)
if CHECK_TOPK:
    _chain_target("spark_ds41.model.sp_prefill", _patch_check_gather)
    _chain_target("spark_ds41.tilelang.attention", _patch_check_core)


if TRACE:
    _chain_target("spark_ds41.tilelang.attention", _trace_attention)
    _chain_target("vllm.v1.worker.gpu.model_runner", _trace_results)
    _chain_target("spark_ds41.sampling.copy_drafts", _trace_proposals)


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
