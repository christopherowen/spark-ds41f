"""Debug only: log each verification step's rows on TP rank 0.

Loaded by ``zz_spark_stepdump.pth`` in every Python process of the container; it does
nothing unless ``SPARK_STEPDUMP=1``. When the vLLM GPU runner module is imported it
wraps ``GPUModelRunner.prepare_attn``: after the step's inputs, positions and slot
mappings are built, it synchronizes and appends one JSON line per step that carries
draft tokens to ``/cache/stepdump/rank0.jsonl``: the row token ids, positions,
query_start_loc, seq_lens, logits indices and the first slot-mapping group. It slows
every such step; it is for the copy-path-band experiment only.
"""

import importlib.abc
import importlib.util
import json
import os
import sys

TARGET = "vllm.v1.worker.gpu.model_runner"
OUT_DIR = "/cache/stepdump"
MAX_ROWS = 512


def _patch(module):
    cls = module.GPUModelRunner
    original = cls.prepare_attn
    state = {"step": 0, "out": None, "rank": None, "failed": False}

    def prepare_attn(self, input_batch, *args, **kwargs):
        result = original(self, input_batch, *args, **kwargs)
        if not state["failed"]:
            try:
                _dump(self, input_batch, result, state)
            except Exception as exc:  # debug hook: never break the step
                state["failed"] = True
                print(f"spark_stepdump: disabled after {exc!r}", file=sys.stderr, flush=True)
        return result

    cls.prepare_attn = prepare_attn


def _dump(runner, input_batch, result, state):
    import torch

    if state["rank"] is None:
        state["rank"] = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
    state["step"] += 1
    if state["rank"] != 0 or not input_batch.num_draft_tokens:
        return
    n = int(input_batch.num_tokens)
    if n > MAX_ROWS:
        return
    torch.cuda.synchronize()
    reqs = int(input_batch.num_reqs)
    _, slot_mappings = result
    record = {
        "step": state["step"],
        "req_ids": list(input_batch.req_ids),
        "num_tokens": n,
        "num_draft_tokens": int(input_batch.num_draft_tokens),
        "ids": input_batch.input_ids[:n].tolist(),
        "pos": input_batch.positions[:n].tolist(),
        "qsl": input_batch.query_start_loc[: reqs + 1].tolist(),
        "qsl_np": [int(v) for v in input_batch.query_start_loc_np[: reqs + 1]],
        "seq": input_batch.seq_lens[:reqs].tolist(),
        "cu_logits": input_batch.cu_num_logits[: reqs + 1].tolist(),
        "logits_idx": input_batch.logits_indices.tolist(),
        "slots0": slot_mappings[0][:n].tolist() if slot_mappings is not None else None,
        "computed": runner.req_states.num_computed_tokens.gpu[input_batch.idx_mapping].tolist(),
    }
    if state["out"] is None:
        os.makedirs(OUT_DIR, exist_ok=True)
        state["out"] = open(os.path.join(OUT_DIR, "rank0.jsonl"), "a", buffering=1)
    state["out"].write(json.dumps(record) + "\n")


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


if os.environ.get("SPARK_STEPDUMP") == "1":
    sys.meta_path.insert(0, _Finder())
