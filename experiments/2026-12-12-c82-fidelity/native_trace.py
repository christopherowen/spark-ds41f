"""Locate batch-sensitive operations with paired, unchanged 1017 prompt histories."""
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
from hosted import digest, require
import native_short
import native_shapes

# The only payloads recorded are the public multiplication questions.
CASES = (0, 5, 6, 12, 33, 34, 44, 64)
COMMON = ("input", "attention", "feed_input", "feed", "choices", "weights")


class Trace:
    def __init__(self):
        self.target = {}
        self.layer = -1
        self.length = None

    def begin(self, batch):
        self.length = len(batch[0][1])
        self.rows = {i: j for j, (i, _) in enumerate(batch) if i in CASES}
        self.target = {i: {} for i in self.rows}
        self.size = len(batch)

    def put(self, name, tensor):
        t = tensor.reshape(self.size, self.length, -1)
        for i, index in self.rows.items():
            key = f"{self.layer}.{name}"
            require(key not in self.target[i], f"{key}: duplicate observation")
            self.target[i][key] = t[index].clone()

    def install(self, net, stack):
        import model

        def start(block, args):
            self.layer = block.layer_id
            self.put("residual", args[0])
            self.put("mix", args[2])

        def observe(name):
            def record(module, args, value):
                self.put(name, value)
            return record

        def gate(module, args, value):
            weights, chosen = value
            ids, order = chosen.sort(-1)
            self.put("choices", ids.int())
            self.put("weights", weights.gather(-1, order))

        for block in net.layers:
            stack.callback(block.register_forward_pre_hook(start).remove)
            for module, name in [(block.attn_norm, "input"), (block.attn.q_norm, "query"),
                                 (block.attn.wq_b, "heads"), (block.attn.kv_norm, "window"),
                                 (block.attn, "attention"), (block.ffn_norm, "feed_input"),
                                 (block.ffn, "feed")]:
                stack.callback(module.register_forward_hook(observe(name)).remove)
            stack.callback(block.ffn.gate.register_forward_hook(gate).remove)

        hc = model.Block.hc_mixes

        def mixes(block, x, fn, scale, base):
            tag = "attention_mix" if fn is block.hc_attn_fn else "expert_mix"
            outputs = hc(block, x, fn, scale, base)
            for name, value in zip(("pre", "post", "comb"), outputs, strict=True):
                self.put(tag + "_" + name, value)
            return outputs

        stack.enter_context(patch.object(model.Block, "hc_mixes", mixes))


def differences(before, after):
    import torch

    require(list(before) == list(after), "different stage order")
    rows = []
    for key, x in before.items():
        y = after[key]
        require(x.shape == y.shape and x.dtype == y.dtype, f"{key}: unmatched observations")
        changes = x != y
        rows.append(torch.stack((changes.sum().float(), changes[-1].sum().float(),
                                 (x.float() - y.float()).abs().max())))
    values = torch.stack(rows).tolist()
    report = {}
    for key, (n, last, peak) in zip(before, values, strict=True):
        if not n:
            continue
        index, name = key.split(".", 1)
        if name not in report:
            report[name] = dict(first=int(index), count=int(n), maximum=peak, last=None)
        if last and report[name]["last"] is None:
            report[name]["last"] = int(index)
    return report


def run(snapshot, baseline, out):
    import torch
    from transformers import AutoTokenizer
    from safetensors.torch import save_file
    native = answers.fidelity.read(out.parent / "canonical.json")
    require(hashlib.sha256(baseline.read_bytes()).hexdigest() == native["baseline"] == answers.BASELINE,
            "wrong standard TP4 result")
    require(native["revision"] == answers.fidelity.REVISION and not out.exists(), "wrong reference or output")
    data = answers.fidelity.read(baseline)["rows"]
    trace = Trace()
    folder = out.with_suffix("")
    folder.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        native_short.setup(snapshot, Path(work))
        import model
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        groups = answers.histories(data, lambda t: tokenizer.encode(t, add_special_tokens=False))
        require(torch.cuda.device_count() == 1, "expected one isolated GPU")
        torch.set_default_dtype(torch.bfloat16)
        torch.set_num_threads(4)
        torch.manual_seed(33377335)
        weights = native_short.Weights(snapshot, stack)
        with torch.device("cuda"), torch.inference_mode(), patch.object(
                model, "sparse_attn", native_short.head_groups(model.sparse_attn)):
            net = native_short.build(snapshot, tokenizer, weights, max_batch_size=64)
            trace.install(net, stack)
            # Always supply the single-request first token. Divergent free-running
            # answers would change the next input, confounding decode comparisons.
            def steps(batch):
                for label, pos, rows in (
                    ("prompt", 0, batch),
                    ("decode", len(batch[0][1]), [(i, [native["rows"][i]["first"]]) for i, _ in batch]),
                ):
                    trace.begin(rows)
                    tokens, logits, _ = net(torch.tensor([ids for _, ids in rows], dtype=torch.long),
                                           start_pos=pos)
                    probs = logits.float().log_softmax(-1)
                    require(torch.equal(tokens, probs.argmax(-1)) and bool(probs.isfinite().all()),
                            f"{label}: invalid scores")
                    yield label, {i: dict(token=int(tokens[j]), top_lp=float(probs[j].max()))
                                  for i, j in trace.rows.items()}

            reports = {"single": {"prompt": {}, "decode": {}}}
            singleton = {}
            for batch in groups.values():
                for i, ids in batch:
                    if i not in CASES:
                        continue
                    ref = native["rows"][i]
                    require(ref["history"] == answers.fidelity.digest(ids), f"case {i}: changed input")
                    for label, scores in steps([(i, ids)]):
                        reports["single"][label][i] = scores[i]
                        singleton[label, i] = trace.target[i]
                    first = reports["single"]["prompt"][i]
                    second = reports["single"]["decode"][i]
                    require(first == dict(token=ref["first"], top_lp=ref["top_lp"]),
                            f"case {i}: native control changed")
                    if ref["length"] == 2:
                        text = tokenizer.decode([first["token"], second["token"]])
                        require(digest(text) == ref["answer"], f"case {i}: changed continuation")
                    paired = {k: v.contiguous().cpu() for k, v in singleton["prompt", i].items()
                              if k.split(".", 1)[1] in COMMON}
                    require(len(paired) == 40 * len(COMMON), f"case {i}: missing checkpoints")
                    save_file(paired, str(folder / f"{i}.safetensors"), metadata={"history": ref["history"]})
                    print("captured", i, flush=True)

            for phase, separate in (("together", False), ("local", True)):
                with ExitStack() as arm:
                    if separate:
                        arm.enter_context(patch.object(native_shapes, "ARMS", {"all": native_shapes.ARMS["all"]}))
                        native_shapes.setup(net, arm)
                    reports[phase] = {"prompt": {}, "decode": {}}
                    for batch in groups.values():
                        for label, scores in steps(batch):
                            for i, score in scores.items():
                                diff = differences(singleton[label, i], trace.target[i])
                                first = next(iter(diff), None)
                                print(phase, label, i, "first", first, diff.get(first),
                                      "router", diff.get("choices"), flush=True)
                                reports[phase][label][i] = dict(**score, earliest=first, stages=diff)
            answers.fidelity.save(out, dict(revision=answers.fidelity.REVISION, reports=reports,
                                           histories={i: native["rows"][i]["history"] for i in CASES},
                                           peak=torch.cuda.max_memory_allocated()))
            return int(any(v["stages"] or any(v[k] != expected for k, expected in
                           reports["single"][label][i].items())
                           for label, rows in reports["local"].items() for i, v in rows.items()))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "standard", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.exit(run(args.snapshot, args.standard, args.out))
