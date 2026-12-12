"""Arithmetic precision controls, using public synthetic questions and local inference only."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity
import hosted
from hosted import require
import native_short


def four_parts(fp32):
    """Split only the WO-B inner dimension. Keep the four summands and sum order fixed."""
    import torch
    import model
    import kernel

    def forward(self, x):
        require(self.weight.dtype == torch.float8_e4m3fn and self.bias is None and x.shape[-1] == 8192,
                "expected FP8 WO-B with 8,192 input channels")
        parts = []
        for a, w, s in zip(x.chunk(4, -1), self.weight.chunk(4, 1),
                           self.weight.scale.chunk(4, 1), strict=True):
            part = w.contiguous()
            part.scale = s.contiguous()
            if not fp32:
                parts.append(model.linear(a.contiguous(), part).float())
                continue
            aq, sc = model.act_quant(a.contiguous(), 32, model.scale_fmt, model.scale_dtype)
            m, k = aq.numel() // aq.size(-1), aq.size(-1)
            z = torch.empty((m, part.size(0)), dtype=torch.float32, device=a.device)
            gemm = kernel.fp8_gemm_kernel(part.size(0), k, block_size=32, out_dtype=kernel.FP32,
                                         scale_dtype=kernel.FE8M0)
            gemm(aq.view(m, k), part, z, sc.view(m, -1), part.scale)
            parts.append(z.view(*x.shape[:-1], -1))
        return ((parts[0] + parts[1]) + (parts[2] + parts[3])).to(x.dtype)

    return forward


def questions():
    for a, b in [(37, 41), (43, 47), (29, 53), (41, 31), (67, 59), (71, 43), (83, 23), (79, 61)]:
        for delta in [None, -5, -3, -2, -1, 1, 2, 3, 5]:
            prefix = "" if delta is None else f"Reference {a + delta}. "
            yield a, b, delta, prefix + f"Return only the result of {a} times {b}."


def served(profile, out):
    post, cfg = hosted.candidate(profile)
    rows = []
    for a, b, delta, message in questions():
        body = hosted.body(message, hosted.LOCAL)
        reply = post(dict(body, seed=0, return_token_ids=True))
        answer = reply["choices"][0]["message"]["content"].strip()
        info = hosted.record("arithmetic", message, hosted.LOCAL, reply)
        rows.append(dict(a=a, b=b, offset=delta, history=fidelity.digest(reply["prompt_token_ids"]),
                         answer=info["answer_sha256"], correct=answer == str(a * b),
                         distractor=delta is not None and answer == str((a + delta) * b)))
    fidelity.save(out, dict(**cfg, rows=rows))
    print("correct", sum(r["correct"] for r in rows), "of", len(rows),
          "used reference number", sum(r["distractor"] for r in rows))
    return int(any(not row["correct"] for row in rows))


def suffix(controls, profile, out):
    """Only later tokens change. Exercise both short TP and sequence-parallel prefill."""
    from rsi_score import predict
    cfg = fidelity.configuration(profile)
    post = fidelity.live_post(profile)
    inputs = fidelity.read(controls)
    require(set(inputs) == {"plain", "reference38", "reference39", "reference40"},
            "missing arithmetic control")
    records, changed = {}, 0
    for name, row in inputs.items():
        prefix, target = row["prompt"], row["winner"]
        pos = len(prefix)
        winner, lp, _ = predict(name, prefix, [target], post)
        results = {}
        for n in (pos + 1, 142, 515, 1031, 2591, 4097):
            ids = prefix + [target] + [32] * (n - pos - 1)
            reply = post(dict(model=fidelity.MODEL, prompt=ids, add_special_tokens=False,
                              return_token_ids=True, max_tokens=1, temperature=0, seed=0,
                              prompt_logprobs=2))
            got = fidelity.completion_score(name, ids, reply, position=pos)
            results[n] = got
            delta = got["target_lp"] - lp[target]
            changed += int(winner != got["top_id"] or delta != 0)
            print(name, n, winner == got["top_id"], delta, flush=True)
        records[name] = dict(direct=dict(winner=winner, lp=lp[target]), lengths=results)
    fidelity.save(out, dict(**cfg, items=records))
    return int(bool(changed))


def compare(before, after):
    left, right = (fidelity.read(file)["rows"] for file in (before, after))
    gained, lost, stable_wrong = [], [], []
    for x, y, (a, b, delta, _) in zip(left, right, questions(), strict=True):
        require(x["history"] == y["history"] and all(
            (r["a"], r["b"], r["offset"]) == (a, b, delta) for r in (x, y)),
            f"unmatched history for {a} * {b}, offset {delta}")
        if x["correct"] != y["correct"]:
            (gained if y["correct"] else lost).append((a, b, delta))
        elif not y["correct"]:
            stable_wrong.append((a, b, delta))
    print("gained", gained, "lost", lost, "wrong in both", stable_wrong)
    return int(bool(lost or stable_wrong))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for mode, fields in (("bf16", "snapshot controls out"), ("fp32", "snapshot controls out"),
                         ("served", "profile out"), ("suffix", "controls profile out"),
                         ("compare", "before after")):
        command = modes.add_parser(mode)
        for field in fields.split():
            command.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        sys.exit(compare(args.before, args.after))
    require(not args.out.exists(), "choose a fresh result path")
    if args.action == "suffix":
        sys.exit(suffix(args.controls, args.profile, args.out))
    if args.action == "served":
        sys.exit(served(args.profile, args.out))
    sys.exit(native_short.run(args.snapshot, args.controls, args.out,
                              projection=lambda: four_parts(args.action == "fp32")))
