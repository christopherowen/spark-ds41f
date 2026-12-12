"""Canonical 1017 answer reference. One real request per forward through EOS."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_answers as answers
from hosted import require
import native_short

def run(snapshot, baseline, out):
    import torch
    from transformers import AutoTokenizer
    require(hashlib.sha256(baseline.read_bytes()).hexdigest() == answers.BASELINE,
            "wrong standard TP4 result")
    require(not out.exists(), "choose fresh output")
    data = answers.fidelity.read(baseline)["rows"]
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        native_short.setup(snapshot, Path(work))
        import model
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        groups = answers.histories(data, lambda t: tokenizer.encode(t, add_special_tokens=False))
        prompts = dict(item for batch in groups.values() for item in batch)
        require(torch.cuda.device_count() == 1, "expected a single GPU")
        torch.set_default_dtype(torch.bfloat16)
        torch.set_num_threads(4)
        torch.manual_seed(33377335)
        weights = native_short.Weights(snapshot, stack)
        with torch.device("cuda"), torch.inference_mode(), patch.object(
                model, "sparse_attn", native_short.head_groups(model.sparse_attn)):
            net = native_short.build(snapshot, tokenizer, weights)
            result = {}
            for i in range(len(data)):
                (_, _, row), = answers.responses(net, tokenizer, [(i, prompts[i])], data, ["native"])
                result[i] = row
                print("case", i, row["correct"], row["first"], row["target_lp"], flush=True)
            ordered = list(result.values())
            answers.fidelity.save(out, dict(revision=answers.fidelity.REVISION,
                                            baseline=answers.BASELINE, rows=ordered,
                                            peak=torch.cuda.max_memory_allocated()))
            print("standard to individual", answers.matched(data, ordered), flush=True)
            return int(any(not row["correct"] for row in result.values()))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "standard", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.exit(run(args.snapshot, args.standard, args.out))
