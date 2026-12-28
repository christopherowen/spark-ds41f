"""Where the directions of the bound's groups may come from, and what one uncertain row costs a step (PyTorch only).

    directions.py OUT.json [--save | --ends]

Every source gives 256 orthonormal directions in an order; the bound has the built groups (16, 64, 256, everything else). Sources:
- served: principal directions of all captured inputs (what the package ships);
- other kinds: of the inputs of the other two kinds of text than the step's;
- only KIND: of a single other kind;
- from the checkpoint alone, no captures: head low / head high (the directions the head's rows use least / most), embed (the input
  embedding's), writers (of the matrices that write into the last layers' residual), gates (the last routers' rows), norm columns
  (the columns with the largest final norm weight). `*` means with the final norm's weights applied.
Then, for the served directions: the share of a step's rows left that its most uncertain row alone causes, and a middle pass that
reads D coded directions (4 bits) of the rows left before the second pass."""
import json, os, re, statistics, sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from count import BANDS, D, FULL, coarse, load_head
from spark_ds41.tilelang import vocab_halves as H

ALL = 5120
ENDS = (*H.GROUP_ENDS, ALL)
MIDDLE = (128, 256, 512, 1024)


def principal(x, low=False):
    """Eigenvectors of x'x by falling eigenvalue (rising if ``low``)."""
    x = x.to(D).float()
    vectors = torch.linalg.eigh(x.T @ x).eigenvectors  # in FP32: FP64 takes half a minute a source here
    return torch.linalg.qr(vectors if low else vectors.flip(1)).Q


def unit(x):
    x = x.to(D).float()
    return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1e-20)


def checkpoint_sources(head):
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def raw(name):
        with safe_open(snapshot / files[name], framework="pt", device=D) as f:
            return f.get_tensor(name).float()

    def load(name):
        value, scale = raw(name), name.removesuffix("weight") + "scale"
        if scale in files:
            s = raw(scale)
            for dim in range(s.dim()):
                s = s.repeat_interleave(-(-value.shape[dim] // s.shape[dim]), dim).narrow(dim, 0, value.shape[dim])
            value = value * s
        return value

    gamma = load("norm.weight").abs()
    last = max(int(m[1]) for m in (re.match(r"layers\.(\d+)\.", k) for k in files) if m)
    writers, gates = [], []
    for layer in range(last - 5, last + 1):
        for part in ("attn.wo_b.weight", "ffn.shared_experts.w2.weight"):
            w = load(f"layers.{layer}.{part}")
            print(part, tuple(w.shape))
            w = w if w.shape[1] == ALL else w.T
            if w.shape[1] == ALL:
                writers.append(w / torch.linalg.matrix_norm(w))
        gates.append(load(f"layers.{layer}.ffn.gate.weight"))
    out = {"head low": principal(head, low=True), "head high": principal(head)}
    for name, x in (("embed", load("embed.weight")), ("writers", torch.cat(writers)), ("gates", torch.cat(gates))):
        out[name] = principal(x); out[name + "*"] = principal(x * gamma)
    # Written by the last layers and little read by the head: the generalised eigenvectors of the two.
    c, m = torch.cat(writers) * gamma, head
    c, m = c.T @ c, m.T @ m
    m = m / m.trace() * ALL + 0.05 * torch.eye(ALL, device=D)
    half = torch.linalg.inv(torch.linalg.cholesky(m))
    vectors = torch.linalg.eigh(half @ c @ half.T).eigenvectors.flip(1)
    out["writers* over head"] = torch.linalg.qr(half.T @ vectors).Q.float()
    out["norm columns"] = torch.eye(ALL, device=D)[:, gamma.argsort(descending=True)]
    return out


def ends(steps, inputs, w):
    """Rows left after the first pass with other cuts between the groups, directions fitted on the other kinds."""
    slack = torch.linalg.vector_norm(w, dim=1) * 5e-4 + 1e-7
    hi = torch.cat([coarse(p) for p in w.split(4096)]); rest = w - hi
    cuts = ((16, 64, 256), (4, 32, 256), (8, 48, 256), (16, 96, 512), (8, 64, 512), (4, 48, 512), (32, 128, 512), (32, 160, 768), (1, 32, 256), (1, 16, 128), (1, 24, 384))
    found = defaultdict(list)
    for kind in inputs:
        u = principal(torch.cat([x for other, x in inputs.items() if other != kind]))[:, :1024].contiguous()
        inside = (rest @ u) ** 2; whole = (rest**2).sum(1)
        norms = {c: torch.stack([*(inside[:, a:z].sum(1) for a, z in zip((0, *c), c)), (whole - inside[:, : c[-1]].sum(1)).clamp_min(0)], 1).sqrt() for c in cuts}
        for s in steps[::3]:
            if s["kind"] != "greedy" or not s["label"].startswith(kind):
                continue
            x = s["x"].to(D).float(); band = next(b for b in BANDS if b[0] <= len(x) <= b[1])
            xn = torch.linalg.vector_norm(x, dim=1, keepdim=True); xu = (x @ u) ** 2
            exact, v = x @ w.T - xn * slack, x @ hi.T
            tops = exact.gather(1, v.topk(4, 1).indices)
            for c in cuts:
                xg = torch.stack([*(xu[:, a:z].sum(1) for a, z in zip((0, *c), c)), (xn[:, 0] ** 2 - xu[:, : c[-1]].sum(1)).clamp_min(0)], 1).sqrt()
                upper = v + xg @ norms[c].T + xn * slack
                found[band, "best", c].append(int((upper >= tops[:, :1]).any(0).sum())); found[band, "best4", c].append(int((upper >= tops.amin(1, keepdim=True)).any(0).sum()))
    rows = [dict(rows=b, want=want, ends=c, steps=len(v), left=round(statistics.fmean(v), 1)) for (b, want, c), v in found.items()]
    for r in sorted(rows, key=lambda r: (r["rows"], r["want"], r["left"])):
        print(r)
    json.dump(rows, open(sys.argv[1], "w"), indent=1)


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.7)
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    kinds = sorted({s["label"].split("/")[0] for s in steps})
    inputs = {kind: unit(torch.cat([s["x"] for s in steps if s["label"].startswith(kind)])) for kind in kinds}
    if "--save" in sys.argv:  # for bench.py --directions KIND, rounded as the shipped ones are; ends here
        os.makedirs("/cache/directions", exist_ok=True)
        for kind in (*kinds, "all"):
            u = principal(torch.cat([x for other, x in inputs.items() if other != kind]))[:, : H.DIRECTIONS]
            u = torch.round(u / u.abs().amax(0) * 127).to(torch.int8).cpu()
            torch.save(u, f"/cache/directions/{'' if kind == 'all' else 'without-'}{kind}.pt")
        Path("/t/here/head_directions.bin").write_bytes(u.T.contiguous().numpy().tobytes())  # what the package ships
        print("saved", kinds); return
    head = load_head(); w = head.float(); n, k = w.shape
    if "--ends" in sys.argv:
        return ends(steps, inputs, w)
    slack = torch.linalg.vector_norm(w, dim=1) * 5e-4 + 1e-7
    hi = torch.cat([coarse(p) for p in w.split(4096)])
    lo = torch.cat([coarse(p) for p in (w - hi).split(4096)])
    r1 = w - hi
    r2 = r1 - lo
    sources = checkpoint_sources(w)
    sources["served"] = principal(torch.cat(list(inputs.values())))
    for kind in kinds:
        sources[f"without {kind}"] = principal(torch.cat([x for other, x in inputs.items() if other != kind]))
        sources[f"only {kind}"] = principal(inputs[kind])
    at = [0, 15, 63, 255, 1023]
    energy = {name: {kind: [round(v, 3) for v in ((x @ u[:, :1024]) ** 2).mean(0).cumsum(0)[at].tolist()] for kind, x in inputs.items()} for name, u in sources.items()}
    print("energy of the inputs in the first 1, 16, 64, 256, 1024 directions")
    for name, e in energy.items():
        print(f"  {name:20}", e)

    def norms(rest, u, ends):
        inside = rest @ u[:, : ends[-2]]
        parts = [(inside[:, a:z] ** 2).sum(1) for a, z in zip((0, *ends[:-2]), ends[:-1])]
        return torch.stack([*parts, ((rest**2).sum(1) - sum(parts)).clamp_min(0)], 1).sqrt()

    tables = {name: (u[:, :256].contiguous(), norms(r1, u, ENDS), norms(r2, u, ENDS)) for name, u in sources.items()}
    served = sources["served"]
    coded = {}
    for d in MIDDLE:
        q = torch.cat([coarse(p) for p in (r1 @ served[:, :d]).split(8192)])
        ends = (64, d, ALL)
        coded[d] = (q, ends, norms(r1 - q @ served[:, :d].T, served, ends))
    del r1, r2
    counts, alone, middle, dropped = defaultdict(list), defaultdict(list), defaultdict(list), 0
    torch.manual_seed(0)
    for s in steps:
        x = s["x"].to(D).float(); rows = len(x); kind = s["label"].split("/")[0]
        band = next(b for b in BANDS if b[0] <= rows <= b[1])
        xn = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        temp = torch.zeros(rows, 1, device=D)
        if s["kind"] == "sampled":
            temp = s["temperature"].to(D).float()[s["expanded_idx_mapping"].to(D).long()][:, None]
        noise = -torch.log(-torch.log(torch.rand(rows, n, device=D).clamp(1e-20, 1 - 1e-7)))
        warm = temp > 0
        score = lambda v: torch.where(warm, v / temp.clamp_min(1e-6) + noise, v)
        exact, v1 = x @ w.T, x @ hi.T
        v2 = v1 + x @ lo.T
        low, best = score(exact - xn * slack), score(exact).argmax(1, keepdim=True)
        tops = low.gather(1, score(v1).topk(4, 1).indices)
        cuts = {"best": tops[:, :1], "best4": tops.amin(1, keepdim=True)}

        def parts(u, ends):
            xu = x @ u[:, : ends[-2]]
            inside = [(xu[:, a:z] ** 2).sum(1) for a, z in zip((0, *ends[:-2]), ends[:-1])]
            return xu, torch.stack([*inside, (xn[:, 0] ** 2 - sum(inside)).clamp_min(0)], 1).sqrt()

        for name, (u, one, two) in tables.items():
            if name.startswith("without ") and name != f"without {kind}" or name == f"only {kind}":
                continue
            _, xg = parts(u, ENDS)
            first, second = score(v1 + xg @ one.T + xn * slack), score(v2 + xg @ two.T + xn * slack)
            for want, cut in cuts.items():
                alive = first >= cut
                dropped += int((~alive.gather(1, best)).sum())
                union = alive.any(0)
                counts[want, s["kind"], band, "other kinds" if name.startswith("without") else name].append((int(union.sum()), int((alive & (second >= cut)).any(0).sum())))
                if name == "served":
                    each = alive.sum(1); worst = int(each.argmax())
                    keep = torch.arange(rows, device=D) != worst
                    alone[want, s["kind"], band].append((int(union.sum()), int(each.max()), int(alive[keep].any(0).sum())))
                    for d, (q, ends, rest) in coded.items():
                        xu, xg2 = parts(served, ends)
                        between = alive & (score(v1 + xu @ q.T + xg2 @ rest.T + xn * slack) >= cut)
                        middle[want, s["kind"], band, d].append((int(union.sum()), int(between.any(0).sum())))
    out = dict(energy=energy, dropped=dropped, sources=[], one_uncertain_row=[], middle_pass=[])
    print("dropped", dropped)
    mean = lambda values: round(statistics.fmean(values), 1)
    for key in sorted(dict.fromkeys(key[:3] for key in counts)):
        print("\n", *key, "steps", len(counts[(*key, "served")]))
        names = [name for name in dict.fromkeys(k[3] for k in counts if k[:3] == key)]
        for name in sorted(names, key=lambda m: mean(c[0] for c in counts[(*key, m)])):
            got = counts[(*key, name)]
            left, full = mean(c[0] for c in got), mean(c[1] for c in got)
            size = round((n * (k / 2 + 16) + left * k / 2 + full * FULL) / (n * k), 3)
            out["sources"].append(dict(want=key[0], kind=key[1], rows=key[2], source=name, steps=len(got), left=left, full=full, bytes=size))
            print(f"  {name:20} left {left:9}  full {full:7}  bytes {size}")
        a = alone[key]
        entry = dict(want=key[0], kind=key[1], rows=key[2], left=mean(v[0] for v in a), most_uncertain_row_alone=mean(v[1] for v in a), without_it=mean(v[2] for v in a))
        out["one_uncertain_row"].append(entry); print("  uncertain row:", entry)
        for d in MIDDLE:
            got = middle[(*key, d)]
            one, two = mean(v[0] for v in got), mean(v[1] for v in got)
            entry = dict(want=key[0], kind=key[1], rows=key[2], directions=d, left=one, after=two, mb_without=round(one * k / 2 / 1e6, 1), mb_with=round((one * d / 2 + two * k / 2) / 1e6, 1))
            out["middle_pass"].append(entry); print("  middle pass:", entry)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
