"""How much a better bound helps the 4-bit first pass, on captured steps (PyTorch only).

    count2.py OUT.json

Two additions to the bound of one 4-bit table, both exact whatever the directions are, so they can only change speed:
- D@b: what the table leaves over of a row, multiplied by D orthonormal directions, is coded in b bits each and added to the score;
- groups: the rest is bounded as the sum over groups of directions of |x in the group| * |rest in the group| (a norm a row and group).
The directions are the principal ones of head inputs of the *other* kinds of text (prose, code, other languages): no step is
counted with directions that saw its own kind."""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

import torch

from count import BANDS, D, FULL, coarse, load_head

ALL = 5120
DESIGNS = {  # name: (bits of the first pass, directions coded, their bits, group ends)
    "4": (4, 0, 0, (ALL,)), "4 g2": (4, 0, 0, (128, ALL)), "4 g3": (4, 0, 0, (128, 1024, ALL)), "4 g6": (4, 0, 0, (32, 128, 512, 1024, 2048, ALL)),
    "16@32": (4, 16, 32, (16, ALL)), "64@8": (4, 64, 8, (64, ALL)), "128@4": (4, 128, 4, (128, ALL)), "128@4 g3": (4, 128, 4, (128, 512, ALL)),
    "128@4 g3b": (4, 128, 4, (128, 1024, ALL)), "128@4 g6": (4, 128, 4, (128, 256, 512, 1024, 2048, ALL)), "256@4": (4, 256, 4, (256, ALL)),
    "256@4 g3": (4, 256, 4, (256, 1024, ALL)), "128@8 g3": (4, 128, 8, (128, 1024, ALL)), "512@4 g3": (4, 512, 4, (512, 1536, ALL)),
    "3+256@8 g6": (3, 256, 8, (128, 256, 512, 1024, 2048, ALL)), "3+512@4 g6": (3, 512, 4, (128, 256, 512, 1024, 2048, ALL)),
}

if "--more" in sys.argv:
    DESIGNS = {"4": DESIGNS["4"]} | {f"4 {ends}": (4, 0, 0, (*ends, ALL)) for ends in (
        (64,), (128,), (256,), (16, 128), (32, 128), (32, 256), (16, 64, 256), (4, 32, 256), (1, 8, 32, 128), (1, 4, 16, 64, 256))} | {
        f"4 {d}@4 {ends}": (4, d, 4, (*ends, ALL)) for d, ends in ((32, (32, 256)), (64, (64,)), (64, (64, 256)), (128, (32, 128)), (128, (128, 256)), (128, (16, 128, 256)))}


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.7)
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    head = load_head(); w = head.float(); n, k = w.shape
    slack = torch.linalg.vector_norm(w, dim=1) * 5e-4 + 1e-7
    firsts = {b: torch.cat([coarse(p, b) for p in w.split(4096)]) for b in {d[0] for d in DESIGNS.values()}}
    low4 = torch.cat([coarse(p) for p in (w - firsts[4]).split(4096)])
    kinds = sorted({s["label"].split("/")[0] for s in steps})
    counts, factor, energy, dropped = defaultdict(list), defaultdict(list), {}, 0
    torch.manual_seed(0)
    for kind in kinds:
        x = torch.cat([s["x"] for s in steps if not s["label"].startswith(kind)]).to(D).float()
        x /= torch.linalg.vector_norm(x, dim=1, keepdim=True)
        u = torch.linalg.eigh((x.T @ x).double() / len(x)).eigenvectors.flip(1).float()
        mine = torch.cat([s["x"] for s in steps if s["label"].startswith(kind)]).to(D).float()
        mine /= torch.linalg.vector_norm(mine, dim=1, keepdim=True)
        e = ((mine @ u) ** 2).mean(0).cumsum(0)
        energy[kind] = {d: round(e[d - 1].item(), 3) for d in (1, 16, 64, 128, 256, 512, 1024, 2048)}
        rests = {b: (w - v) @ u for b, v in firsts.items()}
        rest_second = (w - firsts[4] - low4) @ u
        tables = {}
        for name, (b, d, bits, ends) in DESIGNS.items():
            r = rests[b]
            coded = r[:, :d]
            if d and bits < 32:
                coded = torch.cat([coarse(p, bits) for p in r[:, :d].split(8192)])
            left = r.clone(); left[:, :d] -= coded
            norms = [torch.linalg.vector_norm(left[:, a:z], dim=1) for a, z in zip((0, *ends), ends)]
            tables[name] = (b, d, coded.clone(), ends, norms)
        ends2 = (128, 1024, ALL)
        norms2 = [torch.linalg.vector_norm(rest_second[:, a:z], dim=1) for a, z in zip((0, *ends2), ends2)]
        del rests, rest_second
        for s in steps:
            if not s["label"].startswith(kind):
                continue
            x = s["x"].to(D).float(); rows = len(x)
            band = next(b for b in BANDS if b[0] <= rows <= b[1])
            xn = torch.linalg.vector_norm(x, dim=1, keepdim=True); xu = x @ u
            temp = torch.zeros(rows, 1, device=D)
            if s["kind"] == "sampled":
                temp = s["temperature"].to(D).float()[s["expanded_idx_mapping"].to(D).long()][:, None]
            noise = -torch.log(-torch.log(torch.rand(rows, n, device=D).clamp(1e-20, 1 - 1e-7)))
            warm = temp > 0
            score = lambda v: torch.where(warm, v / temp.clamp_min(1e-6) + noise, v)
            exact = x @ w.T; low = score(exact - xn * slack); best = score(exact).argmax(1, keepdim=True)
            group = lambda ends, norms: sum(torch.linalg.vector_norm(xu[:, a:z], dim=1, keepdim=True) * nn for a, z, nn in zip((0, *ends), ends, norms))
            first = {b: x @ v.T for b, v in firsts.items()}
            second = score(first[4] + x @ low4.T + group(ends2, norms2) + xn * slack)
            for name, (b, d, coded, ends, norms) in tables.items():
                v = first[b] + xu[:, :d] @ coded.T
                g = group(ends, norms)
                upper = score(v + g + xn * slack)
                factor[name].append((g.mean() / (xn * slack / 5e-4).mean()).item())
                tops = low.gather(1, score(v).topk(4, 1).indices)
                for want, column in (("best", 1), ("best4", 4)):
                    cut = tops[:, :column].amin(1, keepdim=True)
                    alive = upper >= cut
                    dropped += int((~alive.gather(1, best)).sum())
                    counts[want, s["kind"], band, name].append((int(alive.any(0).sum()), int((alive & (second >= cut)).any(0).sum()) if b == 4 else 0))
        del tables
    out = dict(energy_in_other_texts_directions=energy, bound_of_norms={k: round(statistics.fmean(v), 4) for k, v in factor.items()}, dropped=dropped, bands=[])
    print(json.dumps(out))
    for want, kind, band in sorted(dict.fromkeys(key[:3] for key in counts)):
        got = counts[want, kind, band, "4"]
        print(f"\n{want} {kind} rows {band} steps {len(got)}")
        for name, (b, d, bits, ends) in DESIGNS.items():
            c = counts[want, kind, band, name]
            one, two = sorted(v[0] for v in c), statistics.fmean(v[1] for v in c)
            first = n * (k * b / 8 + d * bits / 8 + 4 * len(ends))
            mean = statistics.fmean(one)
            row = dict(want=want, kind=kind, rows=band, design=name, left=[one[int(len(one) * q)] for q in (0.5, 0.9, 0.99)], mean=round(mean), full=round(two, 1),
                       straight=round((first + mean * FULL) / (n * k), 3), two_pass=round((first + mean * k / 2 + two * FULL) / (n * k), 3) if b == 4 else None)
            out["bands"].append(row)
            print(f"  {name:11} left p50/90/99 {str(row['left']):24} mean {row['mean']:6}  straight to full {row['straight']:.3f}  two passes {row['two_pass']}, full rows {row['full']}")
    json.dump(out, open(sys.argv[1], "w"), indent=1)


def fit(path):
    """The directions the kernels ship with: principal ones of all captured inputs, 8 bits a value."""
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    x = torch.cat([s["x"] for s in steps]).to(D).double()
    x /= torch.linalg.vector_norm(x, dim=1, keepdim=True)
    values, vectors = torch.linalg.eigh(x.T @ x / len(x))
    u = vectors.flip(1)[:, :256].T
    code = torch.round(u / u.abs().amax(1, keepdim=True) * 127).to(torch.int8)
    back = torch.linalg.qr(code.double().T).Q
    print("rows", len(x), "energy", [round(((x @ back[:, :d]) ** 2).sum(1).mean().item(), 4) for d in (1, 16, 32, 64, 128, 256)])
    torch.save(code.cpu(), path)


if __name__ == "__main__":
    if "--fit" in sys.argv:
        torch.set_grad_enabled(False)
        fit(sys.argv[1])
    else:
        main()
