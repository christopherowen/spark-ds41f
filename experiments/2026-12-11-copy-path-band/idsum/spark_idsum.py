"""Debug only: a checksum of every step's input ids and positions, on every TP rank.

Loaded by ``zz_spark_idsum.pth`` in every Python process of the container; it does nothing
unless ``SPARK_IDSUM=1``. It wraps ``GPUModelRunner.prepare_attn`` and, after each call,
synchronizes and appends ``[step, num_reqs, num_tokens, ids_sum, pos_sum, first req id]``
to ``/cache/idsum/rank<r>.jsonl`` (``ids_sum`` weights each row's id by its row number, so a
changed or moved token changes it). The ranks run the same steps, so their k-th lines
must match; a mismatch names the first step whose verified tokens differ between ranks.
For the copy-path-band experiment only.
"""

import importlib.abc
import importlib.util
import json
import os
import sys

ENABLED = os.environ.get("SPARK_IDSUM") == "1"
OUT_DIR = "/cache/idsum"
STATE = {"step": 0, "out": None, "failed": False, "weights": None}


def _on_prepare(input_batch):
    import torch

    if STATE["failed"]:
        return
    try:
        STATE["step"] += 1
        n = int(input_batch.num_tokens)
        ids = input_batch.input_ids[:n].long()
        pos = input_batch.positions[:n].long()
        w = STATE["weights"]
        if w is None or w.shape[0] < n or w.device != ids.device:
            w = torch.arange(1, max(n, 8192) + 1, device=ids.device, dtype=torch.int64)
            STATE["weights"] = w
        ids_sum = int((ids * w[:n]).sum().item())
        pos_sum = int(pos.sum().item())
        if STATE["out"] is None:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            os.makedirs(OUT_DIR, exist_ok=True)
            STATE["out"] = open(os.path.join(OUT_DIR, f"rank{rank}.jsonl"), "a", buffering=1)
        req = input_batch.req_ids[0] if input_batch.req_ids else ""
        STATE["out"].write(json.dumps([STATE["step"], int(input_batch.num_reqs), n, ids_sum, pos_sum, req]) + "\n")
    except Exception as exc:  # debug hook: never break the step
        STATE["failed"] = True
        print(f"spark_idsum: disabled after {exc!r}", file=sys.stderr, flush=True)


def _patch_runner(module):
    cls = module.GPUModelRunner
    original = cls.prepare_attn

    def prepare_attn(self, input_batch, *args, **kwargs):
        result = original(self, input_batch, *args, **kwargs)
        _on_prepare(input_batch)
        return result

    cls.prepare_attn = prepare_attn
    print("spark_idsum: prepare_attn wrapped", file=sys.stderr, flush=True)


TARGET = "vllm.v1.worker.gpu.model_runner"


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)  # patch the runner module once
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        exec_module = loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch_runner(module)

        loader.exec_module = exec_and_patch
        return spec


if ENABLED:
    sys.meta_path.insert(0, _Finder())
