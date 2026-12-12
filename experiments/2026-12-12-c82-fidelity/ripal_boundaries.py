"""Isolate casts around the FP32 reductions on controlled inputs, CPU only.

Use embeddings of preceding tokens as stimuli. These are not hidden states.
No target word, answer suffix, full forward pass or service is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import component_checks as checks
from fidelity import require

PACKET = "541b5eeb0536fe10a959b73bd9b8132b312099d7cbc2dbf1aa08525ffcb2fdaf"


def streams(checkpoint, packet):
    raw = packet.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PACKET, "unexpected word packet")
    windows = [(row["header"] + case["observed"])[-4:] for row in json.loads(raw).values()
               for case in row["cases"].values()]
    require(len(windows) == 15 and all(len(w) == 4 for w in windows), "incomplete inputs")
    x = checkpoint.get("embed.weight", [i for w in windows for i in w]).float().view(15, 4, 5120)
    return checks.bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20))


def norm_control(partial, accurate, weight):
    """Same operands. Delay only the cast of the input to RMSNorm."""
    def norm(x):
        return checks.bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20) * weight)

    stock, wide, gold = norm(checks.bf(partial)), norm(partial), norm(accurate)
    return dict(elements=gold.numel(), changed=checks.difference(stock, wide)["changed"],
                stock_vs_fp64=checks.difference(stock, gold)["changed"],
                wide_vs_fp64=checks.difference(wide, gold)["changed"])


def compressor(checkpoint, x, layer):
    path = f"layers.{layer}.attn.compressor."
    kv = checkpoint.get(path + "wkv.weight").float()
    weight = checkpoint.get(path + "norm.weight").float()
    gate = checkpoint.get(path + "wgate.weight").float() if layer == 14 else None

    def project(dtype):
        if gate is None:
            return x[:, -1].to(dtype) @ kv.to(dtype).T
        pair = x[:, -2:].to(dtype)
        values = pair @ kv.to(dtype).T
        gates = pair @ gate.to(dtype).T
        return (values * gates.softmax(1)).sum(1)

    return norm_control(project(torch.float32), project(torch.float64), weight)


def collapse(checkpoint, x):
    # Fixed unequal incoming coefficients. The four tokens stand in for
    # streams, not a reconstruction of the checkpoint's learned mixes.
    coef = torch.tensor([.1, .2, .3, .4]).view(1, 4, 1)
    weight = checkpoint.get("layers.20.attn_norm.weight").float()
    return norm_control(checks.ordered_sum((x * coef).movedim(1, 0)),
                        (x.double() * coef.double()).sum(1), weight)


def indexer(checkpoint, x):
    # Exact E2M1 inputs at unit scale, independent keys and queries.
    # This measures the ranking of positions, not the final MLA output.
    rng = torch.Generator().manual_seed(1017)

    def inputs(*shape):
        return torch.tensor(checks.FP4)[torch.randint(16, shape, generator=rng)]

    w = checkpoint.get("layers.20.attn.indexer.weights_proj.weight").float()
    queries = inputs(len(x), 32, 128)
    keys = inputs(32768, 128)
    dots = queries @ keys.T
    weights = (x @ w.T).unsqueeze(-1) / 64
    parts = checks.bf(checks.bf(dots).relu() * checks.bf(weights))
    total = checks.ordered_sum(parts.movedim(1, 0))
    scores = checks.bf(total)
    full = checks.ordered_sum((dots.relu() * weights).movedim(1, 0))
    ref_dots = queries.double() @ keys.double().T
    ref_weights = (x.double() @ w.double().T).unsqueeze(-1) / 64
    gold = (ref_dots.relu() * ref_weights).sum(1)
    require(torch.isfinite(gold).all() and torch.isfinite(full).all(), "non-finite scores")
    result = {}
    for label, candidate in (("bf16_stages", scores), ("keep_final_score", total),
                             ("keep_all", full)):
        result[label] = dict(vs_baseline=checks.selections(scores, candidate, 512),
                             vs_fp64=checks.selections(gold, candidate, 512),
                             blocks_changed=int((checks.block_mask(scores)
                                                 & ~checks.block_mask(candidate)).sum()) // 8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checks.self_test()
    checkpoint = checks.Checkpoint(args.snapshot)
    x = streams(checkpoint, args.packet)
    latest = x[:, -1]
    require(torch.finfo(torch.float16).max == 65504 and torch.finfo(torch.bfloat16).max > 3e38
            and torch.isfinite(checks.bf(torch.tensor([65536.]))).all(), "unexpected float formats")
    print(json.dumps(dict(preceding_windows=x.shape[0], unique_last=len(latest.unique(dim=0)),
                          router=checks.router(checkpoint, latest)[0],
                          ratio1=compressor(checkpoint, x, 20),
                          ratio2=compressor(checkpoint, x, 14),
                          collapse=collapse(checkpoint, x), indexer=indexer(checkpoint, latest)),
                     allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
