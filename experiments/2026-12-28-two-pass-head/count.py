"""How many rows of one Spark's whole head can still win after each pass, on captured steps (no kernels, PyTorch only).

    count.py OUT.json

Tables, all with a certified Cauchy-Schwarz bound a row:
- 8:      the serving table (8 bits at once);
- 4:      4 bits a weight, one scale and one residual norm a row; `4+4` adds 4 bits of the residual with its own scale.
- 2, 3:   fewer bits in the first pass, the rest of the 8 in the second (its bound is taken from 4+4).
Refinements of the first bound:
- blocks: a residual norm for each of 16 column blocks;
- D:      the residual's products with D fixed directions are stored a row and added exactly, so only the part of the
          input outside those directions meets the residual norm. Directions: `x` the principal ones of the captured
          inputs of the other half of the requests, `w` those of the head's own rows.
The cut is the exact score of the first pass's best row (best token) or of its fourth best (best four), as serving takes
it. Sampled rows add Gumbel noise to score / temperature; the noise is drawn here, not the served one."""
import json, os, statistics, sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from spark_ds41.tilelang.vocab import build_screen_weights, pack_bf16_weight

FULL, BANDS = 7680, ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128))
DIRECTIONS = (1, 4, 16, 32, 64, 128)
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.17, 0.14, 0.12, 0.1)
D = "cuda"


def load_head():
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(k for k in ("head.weight", "lm_head.weight") if k in files)
    with safe_open(snapshot / files[name], framework="pt", device=D) as f:
        return f.get_tensor(name).bfloat16()


def coarse(w, bits=4):
    """FP32 rows as 2**bits even levels with the scale of least error: the values."""
    top = 2**bits - 1
    amax = w.abs().amax(1).clamp_min(1e-20)
    best, out = torch.full_like(amax, float("inf")), torch.zeros_like(w)
    for clip in CLIPS:
        s = (amax * clip / top)[:, None]
        v = (2 * torch.round((w / s + top) / 2).clamp_(0, top) - top) * s
        e = torch.linalg.vector_norm(w - v, dim=1)
        better = e < best
        best = torch.where(better, e, best)
        out[better] = v[better]
    return out


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.5)
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    head = load_head()
    w = head.float()
    n, k = w.shape
    norm = torch.linalg.vector_norm(w, dim=1)
    q8, s8, b8, tol = build_screen_weights(pack_bf16_weight(head.clone()))
    w8 = torch.where(q8 >= 128, -1.0, 1.0) * (q8 & 127).float() / 128 * s8[:, None]
    del q8
    w4 = torch.cat([coarse(p) for p in w.split(4096)])
    r4 = w - w4
    w44 = torch.cat([coarse(p) for p in r4.split(4096)])
    r44 = torch.linalg.vector_norm(r4 - w44, dim=1)
    w44 += w4
    slack = norm * 5e-4 + 1e-7
    r4n = torch.linalg.vector_norm(r4, dim=1)
    few = {bits: torch.cat([coarse(p, bits) for p in w.split(4096)]) for bits in (2, 3)}
    r4b = torch.linalg.vector_norm(r4.view(n, 16, -1), dim=2)
    info = dict(steps=len(steps), rows=sum(len(s["x"]) for s in steps), head=[n, k],
                residual_of_norm={"8": (b8 / norm).mean().item(), "4": (r4n / norm).mean().item(), "4+4": (r44 / norm).mean().item()})

    names = sorted({s["label"] for s in steps})
    half = {name: i % 2 for i, name in enumerate(names)}
    bases = {}
    for h in (0, 1):  # the directions used for half h come from the other half
        x = torch.cat([s["x"] for s in steps if half[s["label"]] != h]).to(D).float()
        x = x / torch.linalg.vector_norm(x, dim=1, keepdim=True)
        value, vector = torch.linalg.eigh((x.T @ x).double() / len(x))
        bases["x", h] = vector.flip(1)[:, : max(DIRECTIONS)].float()
        info[f"input_energy_{h}"] = {d: round((value.flip(0)[:d].sum() / value.sum()).item(), 4) for d in DIRECTIONS}
        heavy = (x * x).mean(0).sort(descending=True).values
        info[f"input_energy_in_heaviest_columns_{h}"] = {d: round(heavy[:d].sum().item(), 4) for d in DIRECTIONS}
    vector = torch.linalg.eigh((w.T @ w).double()).eigenvectors.flip(1)[:, : max(DIRECTIONS)].float()
    bases["w", 0] = bases["w", 1] = vector
    r4u = {key: r4 @ u for key, u in bases.items()}
    fewu = {(bits, h): (w - v) @ bases["x", h] for bits, v in few.items() for h in (0, 1)}
    fewn = {bits: torch.linalg.vector_norm(w - v, dim=1) for bits, v in few.items()}
    r4p = {(key, d): (r4n**2 - (ru[:, :d] ** 2).sum(1)).clamp_min(0).sqrt() for key, ru in r4u.items() for d in DIRECTIONS}
    del r4

    counts = defaultdict(list)
    torch.manual_seed(0)
    dropped = 0
    captured = defaultdict(list)
    for s in steps:
        x, h = s["x"].to(D).float(), half[s["label"]]
        rows = len(x)
        band = next(b for b in BANDS if b[0] <= rows <= b[1])
        xn = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        temp = torch.zeros(rows, 1, device=D)
        if s["kind"] == "sampled":
            temp = s["temperature"].to(D).float()[s["expanded_idx_mapping"].to(D).long()][:, None]
        noise = -torch.log(-torch.log(torch.rand(rows, n, device=D).clamp(1e-20, 1 - 1e-7)))
        warm = temp > 0

        def score(v):
            return torch.where(warm, v / temp.clamp_min(1e-6) + noise, v)

        exact, v4, v44, v8 = x @ w.T, x @ w4.T, x @ w44.T, x @ w8.T
        low = score(exact - xn * tol)
        se, s4 = score(exact), score(v4)
        upper = {"8": v8 + xn * b8, "4": v4 + xn * (r4n + slack)}
        upper["blocks"] = torch.minimum(upper["4"], v4 + torch.linalg.vector_norm(x.view(rows, 16, -1), dim=2) @ r4b.T + xn * slack)
        for basis in ("x", "w"):
            key = (basis, h)
            xu = x @ bases[key]
            for d in DIRECTIONS:
                away = (xn**2 - (xu[:, :d] ** 2).sum(1, keepdim=True)).clamp_min(0).sqrt()
                upper[f"{basis}{d}"] = v4 + xu[:, :d] @ r4u[key][:, :d].T + away * r4p[key, d] + xn * slack
                if d in (16, 64):
                    captured[f"{basis}{d}", band].append((away / xn).mean().item())
        for bits, v in few.items():
            vb, xu, ru = x @ v.T, x @ bases["x", h], fewu[bits, h]
            upper[f"{bits}"] = vb + xn * (fewn[bits] + slack)
            for d in (16, 64):
                away = (xn**2 - (xu[:, :d] ** 2).sum(1, keepdim=True)).clamp_min(0).sqrt()
                rest = (fewn[bits] ** 2 - (ru[:, :d] ** 2).sum(1)).clamp_min(0).sqrt()
                upper[f"{bits}x{d}"] = vb + xu[:, :d] @ ru[:, :d].T + away * rest + xn * slack
        second = score(v44 + xn * (r44 + slack))
        best = se.argmax(1, keepdim=True)
        tops = {"best": low.gather(1, s4.topk(4, 1).indices), }
        for want, column in (("best", 0), ("best4", 3)):
            cut = tops["best"][:, : column + 1].amin(1, keepdim=True)
            for name, u in upper.items():
                alive = score(u) >= cut
                dropped += int((~alive.gather(1, best)).sum())
                one = int(alive.any(0).sum())
                two = 0 if name == "8" else int((alive & (second >= cut)).any(0).sum())
                counts[want, s["kind"], band, name].append((one, two))
    out = dict(info=info, dropped=dropped, bands=[])
    today8 = n * k
    print(json.dumps(info, indent=1), "dropped", dropped)
    for want, kind, band in dict.fromkeys(key[:3] for key in counts):
        eight = [one for one, _ in counts[want, kind, band, "8"]]
        today = today8 + statistics.fmean(eight) * FULL
        entry = dict(want=want, kind=kind, rows=band, steps=len(eight), full_rows_today=round(statistics.fmean(eight), 1), designs={})
        for (a, b, c, name), got in counts.items():
            if (a, b, c) != (want, kind, band) or name == "8":
                continue
            bits = int(name[0]) if name[0] in "234" else 4
            basis, _, d = name.lstrip("234").partition("x" if "x" in name else "w")
            extra = 64 if name == "blocks" else 4 * int(d or 0)
            one, two = [g[0] for g in got], [g[1] for g in got]
            first = n * (k * bits // 8 + extra)
            entry["designs"][name] = dict(
                left=[sorted(one)[int(len(one) * q)] for q in (0.5, 0.9, 0.99)], left_mean=round(statistics.fmean(one)),
                full=[sorted(two)[int(len(two) * q)] for q in (0.5, 0.9, 0.99)], full_mean=round(statistics.fmean(two), 1),
                two_pass=round((first + statistics.fmean(one) * k * (8 - bits) / 8 + statistics.fmean(two) * FULL) / today, 3),
                straight_to_full=round((first + statistics.fmean(one) * FULL) / today, 3))
        out["bands"].append(entry)
        print(f"\n{want} {kind} rows {band} steps {len(eight)} full rows today {entry['full_rows_today']}")
        for name, e in entry["designs"].items():
            print(f"  {name:7} left p50/90/99 {e['left']} mean {e['left_mean']:6}  full {e['full']} mean {e['full_mean']:7}  bytes {e['two_pass']:.3f}  without the lower half {e['straight_to_full']:.3f}")
    out["away_from_directions"] = {f"{name} {band}": round(statistics.fmean(v), 3) for (name, band), v in captured.items()}
    print(json.dumps(out["away_from_directions"]))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
