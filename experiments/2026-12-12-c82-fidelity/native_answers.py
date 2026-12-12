"""Replay the frozen multiplication cases in the 1017 checkpoint, without a serving engine."""
import argparse
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
from hosted import digest, require, OUTPUT_LIMIT
import native_short
from projection_controls import questions
from rsi_cases import CHAT_PREFIX, CHAT_SUFFIX

BASELINE = "fa7a46482a27f2b39d1071dcb566fbccf78418b172e4c855e5002bf4564e567f"


def histories(data, encode):
    """Match the actual served history for every question, with no padding or rewritten text."""
    batches = {}
    for i, (row, spec) in enumerate(zip(data, questions(), strict=True)):
        a, b, delta, text = spec
        prompt = CHAT_PREFIX + encode(text) + CHAT_SUFFIX
        require((row["a"], row["b"], row["offset"]) == (a, b, delta)
                and fidelity.digest(prompt) == row["history"], f"question {i}: changed input")
        batches.setdefault(len(prompt), []).append((i, prompt))
    return batches


def grade(a, b, offset, answer, stopped):
    text = answer.strip()
    return dict(correct=stopped and text == str(a * b),
                distractor=stopped and offset is not None and text == str((a + offset) * b),
                answer=digest(answer), stopped=stopped)


def sentences(rows):
    """An exact template diagnostic only. Never change the strict answer grade."""
    return [i for i, (row, (a, b, _, _)) in enumerate(zip(rows, questions(), strict=True))
            if row.get("stopped", True) and row["answer"] == digest(f"{a} times {b} is {a * b}.")]


def matched(a, b):
    result = dict(left=0, right=0, same=0, fixed=[], lost=[], shared_errors=[], distractor=0)
    for i, (x, y, spec) in enumerate(zip(a, b, questions(), strict=True)):
        require(x["history"] == y["history"] and all(
            (v["a"], v["b"], v["offset"]) == spec[:3] for v in (x, y)), f"history mismatch at {i}")
        result["left"] += x["correct"]
        result["right"] += y["correct"]
        result["same"] += x["answer"] == y["answer"]
        result["distractor"] += y["distractor"]
        if x["correct"] != y["correct"]:
            result["fixed" if y["correct"] else "lost"].append(i)
        elif not y["correct"]:
            result["shared_errors"].append(i)
    return result


def responses(net, tokenizer, batch, data, names):
    import torch

    # Only the actual requested token histories enter the network. A stopped
    # row stays parked at EOS while other rows in its batch finish.
    rows = batch * len(names)
    prompts = torch.tensor([ids for _, ids in rows], dtype=torch.long, device="cuda")
    n = prompts.size(1)
    result = [{} for _ in rows]
    texts = [[] for _ in rows]
    done = [False] * len(rows)
    inputs, position = prompts, 0
    for step in range(OUTPUT_LIMIT):
        top, logits, _ = net(inputs, start_pos=position)
        lp = logits.float().log_softmax(-1)
        require(lp.ndim == 2 and len(lp) == len(rows) and bool(lp.isfinite().all())
                and torch.equal(lp.argmax(-1), top), f"length {n} step {step}: invalid scores")
        ids = top.tolist()
        if step == 0:
            targets = [tokenizer.encode(str(data[i]["a"] * data[i]["b"]),
                                        add_special_tokens=False)[0] for i, _ in rows]
            want = lp[torch.arange(len(rows)), torch.tensor(targets)].tolist()
            best = lp.max(-1).values.tolist()
            for j in range(len(rows)):
                result[j].update(first=ids[j], first_correct=ids[j] == targets[j],
                                 target_lp=want[j], top_lp=best[j])
        for j, token in enumerate(ids):
            if done[j]:
                ids[j] = tokenizer.eos_token_id
            elif token == tokenizer.eos_token_id:
                done[j] = True
            else:
                texts[j].append(token)
        print("prompt", n, "step", step, "finished", sum(done), "of", len(rows), flush=True)
        if all(done):
            break
        position = n + step
        inputs = torch.tensor(ids, dtype=torch.long, device="cuda")[:, None].contiguous()
    for j, (i, _) in enumerate(rows):
        info = {k: data[i][k] for k in ("a", "b", "offset", "history")}
        yield names[j // len(batch)], i, dict(**info, **result[j], length=len(texts[j]),
                                              **grade(info["a"], info["b"], info["offset"],
                                                      tokenizer.decode(texts[j]), done[j]))


def original(net, stack):
    return ["native"], dict


def run(snapshot, baseline, out, *, setup=original, arms=1):
    import torch
    from transformers import AutoTokenizer
    require(hashlib.sha256(baseline.read_bytes()).hexdigest() == BASELINE, "wrong standard TP4 run")
    data = fidelity.read(baseline)["rows"]
    require(not out.exists(), "choose a fresh result path")
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        native_short.setup(snapshot, Path(work))
        import model

        require(torch.cuda.device_count() == 1, "expected one isolated GPU")
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        batches = histories(data, lambda text: tokenizer.encode(text, add_special_tokens=False))
        torch.set_default_dtype(torch.bfloat16)
        torch.set_num_threads(4)
        torch.manual_seed(33377335)
        weights = native_short.Weights(snapshot, stack)
        with torch.device("cuda"), torch.inference_mode(), patch.object(
                model, "sparse_attn", native_short.head_groups(model.sparse_attn)):
            net = native_short.build(snapshot, tokenizer, weights, max_batch_size=arms * max(map(len, batches.values())))
            names, trace = setup(net, stack)
            require(len(set(names)) == len(names) == arms, "unexpected experiment layout")
            runs = {name: [None] * len(data) for name in names}
            for length, batch in batches.items():
                print("length", length, "batch", len(batch), "arms", names, flush=True)
                for name, i, result in responses(net, tokenizer, batch, data, names):
                    runs[name][i] = result
                print("peak", torch.cuda.max_memory_allocated(), flush=True)
            report = dict(revision=fidelity.REVISION, baseline=BASELINE, runs=runs, routes=trace(),
                          peak=torch.cuda.max_memory_allocated())
            fidelity.save(out, report)
    for name in names:
        print(name, "vs standard", matched(data, runs[name]), flush=True)
    return int(any(not row["correct"] for group in runs.values() for row in group))


def compare(baseline, path, repeat):
    data = fidelity.read(baseline)["rows"]
    ref, trial = [fidelity.read(file) for file in (path, repeat)]
    require(hashlib.sha256(baseline.read_bytes()).hexdigest() == BASELINE
            and ref["baseline"] == trial["baseline"] == BASELINE
            and ref["revision"] == trial["revision"] == fidelity.REVISION, "unmatched test")
    left = ref["runs"]["native"]
    print("standard to native", matched(data, left))
    for name, group in trial["runs"].items():
        print("native to", name, matched(left, group))
        print("mean first-token nll", -math.fsum(r["target_lp"] for r in group) / len(group))
    rows = trial["runs"]["native"]
    drift = [i for i, (x, y) in enumerate(zip(left, rows, strict=True)) if x != y]
    print("changed native rows", drift)
    return int(bool(drift) or any(not r["correct"] for r in rows))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for name, paths in (("native", "snapshot standard out"), ("compare", "standard native repeat")):
        p = modes.add_parser(name)
        for key in paths.split():
            p.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        sys.exit(compare(args.standard, args.native, args.repeat))
    sys.exit(run(args.snapshot, args.standard, args.out))
