"""CPU component controls using read-only 1017 slices. No server, full model or GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity

INDEX = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"
FP4 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def bf(x):
    return x.bfloat16().float()


def mxfp8(x):
    """E4M3, one power-of-two scale per 32 values. Return the reconstructed values."""
    blocks = x.float().unflatten(-1, (-1, 32))
    maximum = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(maximum / 448)))
    data = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (data.float() * scale).flatten(-2)


def expand_fp4(packed, scales):
    x = packed.view(torch.uint8)
    table = torch.tensor(FP4)
    # Index via int32 to avoid byte-mask indexing.
    pair = torch.stack((table[(x & 15).int()], table[(x >> 4).int()]), dim=-1)
    return (pair.reshape(*scales.shape, 32) * scales.float().unsqueeze(-1)).flatten(-2)


class Checkpoint:
    def __init__(self, path):
        index = (path / "model.safetensors.index.json").read_bytes()
        fidelity.require(hashlib.sha256(index).hexdigest() == INDEX, "wrong 1017 checkpoint index")
        self.files = json.loads(index)["weight_map"]
        self.path = path

    def get(self, name, rows=None):
        with safe_open(self.path / self.files[name], framework="pt", device="cpu") as f:
            if rows is None:
                return f.get_tensor(name)
            table = f.get_slice(name)
            return torch.stack([table[i] for i in rows])

    def expert(self, index, matrix):
        name = f"layers.0.ffn.experts.{index}.{matrix}"
        return expand_fp4(self.get(name + ".weight"), self.get(name + ".scale"))


def difference(a, b):
    fidelity.require(a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),
                     "invalid comparison tensors")
    delta = (a - b).double()
    return dict(changed=int((a != b).sum()), total=a.numel(),
                max_abs=float(delta.abs().max()),
                relative_l2=float(delta.norm() / a.double().norm().clamp_min(1e-30)))


def ordered_sum(x):
    value = torch.zeros_like(x[0], dtype=torch.float32)
    for partial in x:
        value += partial
    return value


def choose(scores, k):
    return scores.argsort(dim=-1, descending=True, stable=True)[..., :k]


def selections(a, b, k):
    """Count set changes separately from exchanges exactly tied on the first side."""
    ia, ib = choose(a, k), choose(b, k)
    mask_a = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, ia, True)
    mask_b = torch.zeros_like(b, dtype=torch.bool).scatter_(-1, ib, True)
    lost, gained = mask_a & ~mask_b, mask_b & ~mask_a
    first = a.masked_fill(~lost, -torch.inf).amax(-1)
    last = a.masked_fill(~gained, torch.inf).amin(-1)
    return dict(rows=a.shape[0], changed_rows=int(lost.any(-1).sum()),
                replaced=int(lost.sum()), strict_rows=int((first > last).sum()))


def route(logits, bias):
    raw = F.softplus(logits).sqrt()
    scores = raw + bias
    picked = choose(scores, 6)
    weight = raw.gather(-1, picked)
    return scores, picked, 1.5 * (weight / (weight.sum(-1, keepdim=True) + 1e-20))


def router(checkpoint, x):
    gate = checkpoint.get("layers.0.ffn.gate.weight").float()
    bias = checkpoint.get("layers.0.ffn.gate.bias").float()
    logits = x @ gate.T
    scores, ids, weights = route(logits, bias)
    # Fix the selected experts AND their weights for all downstream controls.
    split_logits = ordered_sum([u @ v.T for u, v in zip(x.chunk(4, -1), gate.chunk(4, -1))])
    values = scores.topk(7).values
    controls = dict(gate_split=selections(scores, route(split_logits, bias)[0], 6),
                    gate_bf16=selections(scores, route(bf(logits), bias)[0], 6),
                    no_bias_control=selections(scores, route(logits, 0.)[0], 6),
                    min_sixth_seventh_gap=float((values[:, 5] - values[:, 6]).min()))
    return controls, ids, weights


def moe(checkpoint, x):
    controls, ids, weights = router(checkpoint, x)
    q = mxfp8(x)
    shape = (*ids.shape, x.shape[-1])
    full, unrounded, split, partial = [torch.empty(shape) for _ in range(4)]
    chunks = torch.empty((4, *shape))
    changed = total = 0
    for expert in ids.unique().tolist():
        rows, slot = torch.where(ids == expert)
        inp = q[rows]
        g = bf(inp @ checkpoint.expert(expert, "w1").T).clamp_max(10.)
        up = bf(inp @ checkpoint.expert(expert, "w3").T).clamp(-10., 10.)
        act = (F.silu(g) * up) * weights[rows, slot, None]
        rounded, bypass = mxfp8(bf(act)), mxfp8(act)
        changed += int((rounded != bypass).sum())
        total += rounded.numel()
        w = checkpoint.expert(expert, "w2")
        full[rows, slot] = bf(rounded @ w.T)
        unrounded[rows, slot] = bf(bypass @ w.T)
        parts = torch.stack([a @ b.T for a, b in zip(rounded.chunk(4, -1), w.chunk(4, -1))])
        split[rows, slot] = bf(ordered_sum(parts))
        partial[rows, slot] = bf(ordered_sum(bf(parts)))
        chunks[:, rows, slot] = bf(parts)

    # Six routed experts only. No shared-expert or residual term. These arrays
    # differ solely by the location of rounding, including the final rank fold.
    rank_outputs = ordered_sum(chunks.movedim(2, 0))
    controls.update(
        reconstructed_activations=dict(changed=changed, total=total),
        skip_activation_round=difference(full, unrounded),
        change_dot_order=difference(full, split),
        round_width_partials=difference(split, partial),
        round_rank_sum=difference(bf(ordered_sum(rank_outputs)), bf(ordered_sum(bf(rank_outputs)))))
    return controls


def block_mask(scores):
    """Layer 20 ranks blocks of eight and always keeps the latest (possibly partial) block."""
    width = scores.shape[-1]
    padded = F.pad(scores, (0, -width % 8), value=-torch.inf)
    blocks = padded.unflatten(-1, (-1, 8)).amax(-1)
    blocks[:, -1] = torch.inf
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(1, choose(blocks, 2048), True)
    return keep.repeat_interleave(8, dim=-1)[:, :width]


def attention(checkpoint, x, positions):
    # Fixed, exactly representable E2M1 queries and keys. Both layouts start
    # with the same per-head BF16 contributions. Only the sum grouping changes.
    rng = torch.Generator().manual_seed(1017)

    def inputs(*shape):
        return torch.tensor(FP4)[torch.randint(16, shape, generator=rng)]

    def heads(layer):
        w = checkpoint.get(f"layers.{layer}.attn.indexer.weights_proj.weight")
        weights = bf(x @ w.float().T) / 64
        q = inputs(32, 128)
        # Bound key and per-head storage even at one million positions.
        width = max(positions)
        full = torch.empty(len(x), width)
        grouped = torch.empty_like(full)
        for start in range(0, width, 16393):
            part = slice(start, min(start + 16393, width))
            k = inputs(part.stop - start, 128)
            dots = bf(q @ k.T).relu()
            contributions = bf(weights.T.unsqueeze(-1) * dots.unsqueeze(1))
            full[:, part] = bf(ordered_sum(contributions))
            groups = [bf(ordered_sum(c)) for c in contributions.chunk(4)]
            grouped[:, part] = bf(ordered_sum(groups))
        return full, grouped

    source, grouped_source = heads(20)
    consumer, grouped_consumer = heads(24)
    result = {}
    for pos in positions:
        a, b = source[:, :pos], grouped_source[:, :pos]
        domain, alternative = block_mask(a), block_mask(b)
        for mask in (domain, alternative):
            expected = pos if pos <= 16384 else 2047 * 8 + ((pos - 1) % 8 + 1)
            fidelity.require(mask[:, -1].all() and (mask.sum(-1) == expected).all(),
                             f"bad candidate pool at position {pos}")
        c, d = consumer[:, :pos], grouped_consumer[:, :pos]
        retained = c.masked_fill(~domain, -torch.inf)
        pool = selections(retained, c.masked_fill(~alternative, -torch.inf), 512)
        # A newly eligible candidate had no score in the first pool.
        del pool["strict_rows"]
        result[pos] = dict(
            source=selections(a, b, 512),
            removed_candidates=int((domain & ~alternative).sum()),
            pool_only=pool,
            consumer_only=selections(retained, d.masked_fill(~domain, -torch.inf), 512))
    return result


def self_test():
    # Fixed ties and a strict exchange must not be conflated.
    a = torch.tensor([[2., 1., 1.], [2., 1., 0.]])
    b = torch.tensor([[2., 0., 1.], [2., 0., 1.]])
    fidelity.require(selections(a, b, 2) == dict(rows=2, changed_rows=2, replaced=2, strict_rows=1),
                     "tie control failed")
    # Newest low block is pinned. An earlier low block must be evicted instead.
    x = torch.arange(16385).float()[None]
    x[0, -1] = -1
    mask = block_mask(x)
    fidelity.require(mask[0, -1] and mask[0, 8:].all() and not mask[0, :8].any(),
                     "newest candidate not pinned")
    # Check all FP4 nibbles, low first, and a scale change across a 32-wide boundary.
    nibble = torch.arange(64) % 16
    packed = (nibble[::2] + 16 * nibble[1::2]).to(torch.uint8)
    expected = torch.tensor(FP4).repeat(4)
    expected[32:] *= 2.
    fidelity.require(torch.equal(expand_fp4(packed, torch.tensor([1., 2.])), expected),
                     "bad FP4 unpack or scale stride")
    z = torch.zeros(1, 64)
    z[0, 0], z[0, 32] = 448., 896.
    fidelity.require(torch.equal(mxfp8(z), z), "bad power-of-two scale")
    logits = torch.zeros(1, 8)
    _, ids, weights = route(logits, torch.arange(8).float())
    _, other_ids, other = route(logits, -torch.arange(8).float())
    fidelity.require(ids.tolist() == [[7, 6, 5, 4, 3, 2]] and other_ids.tolist() == [[0, 1, 2, 3, 4, 5]],
                     "bias must change selection")
    fidelity.require(torch.equal(weights, other) and (weights == weights[0, 0]).all(),
                     "bias changed relative weights")
    # Six equal FP32 scores need not normalize to exactly 1/4.
    torch.testing.assert_close(weights, torch.full_like(weights, .25),
                               rtol=torch.finfo(torch.float32).eps, atol=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    self_test()
    packet = fidelity.validate(fidelity.read(args.packet))
    w = Checkpoint(args.snapshot)
    # Use the embedding of the final *visible* token as a controlled stimulus.
    # This is not the model's hidden state and includes no target token.
    rows = [packet[name][-2] for name in fidelity.SITES]

    def normalized(tokens):
        x = w.get("embed.weight", tokens).float()
        return bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20))

    x = normalized(rows)
    sample = list(dict.fromkeys(t for ids in packet.values() for t in ids[:-1]))[:1024]
    fidelity.require(len(sample) == 1024, "insufficient unique gate inputs")
    # Keep one query fixed across the full ladder. Include the last storage
    # slot too, which would leave no room for an API completion.
    long_positions = sorted(set(fidelity.lengths(1048576)) | {1048576})
    report = dict(revision=fidelity.REVISION, rows=len(rows), distinct_inputs=len(set(rows)),
                  moe=moe(w, x), gate_sample=router(w, normalized(sample))[0],
                  attention=attention(w, x, (512, 513, 16384, 16385, 16392, 16393)),
                  long_attention=attention(w, x[:1], long_positions))
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
