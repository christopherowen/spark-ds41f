"""The whole head on captured steps: today's 8-bit pass against the two halves, in alternating pairs with a cold L2 cache.

    bench.py OUT.json [--one-pass served|never|always] [--join N] [--first TILE:JSON] [--second TILE:JSON] [--refine-grid N] [--rows LO-HI] [--parts] [--check]

--one-pass picks which steps read both halves at once (served: as the package decides); --join N puts captured steps of the same
request group together until they hold N rows, for widths that were not captured. --first, --second and --refine-grid try other kernel settings; --parts also times each kernel alone; --check compares every
captured step instead of the timed ones only. Exit 0 if every compared step has the same bits in both."""
import argparse, json, os, statistics, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from spark_ds41.tilelang import vocab as V, vocab_halves as H

BANDS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 127))
D = "cuda"
ask = argparse.ArgumentParser()
ask.add_argument("out"); ask.add_argument("--first", action="append", default=[]); ask.add_argument("--second", action="append", default=[])
ask.add_argument("--refine-grid", type=int); ask.add_argument("--rows", default="1-127"); ask.add_argument("--timed", type=int, default=30)
ask.add_argument("--repeats", type=int, default=5); ask.add_argument("--parts", action="store_true"); ask.add_argument("--check", action="store_true")
ask.add_argument("--one-pass", choices=("served", "never", "always"), default="served"); ask.add_argument("--join", type=int, default=0)
ask.add_argument("--gap", type=float, default=0.0, help="best four of greedy steps only within this gap of the best, as relaxed acceptance asks")
ask.add_argument("--directions", help="KIND: time only this kind of text, with directions fitted on the other kinds (directions.py --save writes them)")
opt = ask.parse_args()
if opt.directions:
    _held_out = torch.load(f"/cache/directions/without-{opt.directions}.pt", weights_only=True)
    H._orthonormal = lambda k, device: torch.linalg.qr(_held_out.to(device).double()).Q
if opt.one_pass != "served":
    H.in_one_pass = lambda rows, top_k, near=False: opt.one_pass == "always"
for table, given in ((H.FIRST_CONFIGS, opt.first), (H.SECOND_CONFIGS, opt.second)):
    for text in given:
        tile, _, config = text.partition(":")
        table[int(tile)] = json.loads(config)


def load_layers():
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(k for k in ("head.weight", "lm_head.weight") if k in files)
    with safe_open(snapshot / files[name], framework="pt", device=D) as f:
        weight = f.get_tensor(name).bfloat16()
    packed = V.pack_bf16_weight(weight)
    layers = []
    for halves in (False, True):
        layer = SimpleNamespace(
            weight=packed.values, weight_exception_rows=packed.exception_rows, weight_exception_entries=packed.exception_entries,
            weight_row_offsets=packed.row_offsets, packed_bf16_in_features=weight.shape[1], packed_bf16_exceptions=packed.exceptions,
            packed_bf16_exponent_base=packed.exponent_base, tilelang_vocab_dtype=torch.float32, tilelang_head_halves=halves)
        V.prepare_packed_head(layer, torch.float32)
        layers.append(layer)
    if opt.refine_grid:
        n, k, base = weight.shape[0], weight.shape[1], packed.exponent_base
        for fn, kernels, at in ((V.refine_vocab_greedy_partials, layers[1].tilelang_vocab_greedy, 4),
                                (V.refine_vocab_coupled_partials, layers[1].tilelang_vocab_coupled, 5)):
            block_n, threads, groups = V._refine_tile_config(n, k, 16, V.screen_tile_config(16, k))
            own = fn(n, k, base, block_M=16, block_N=block_n, threads=threads, step_groups=groups, out_dtype=V.T.float32, grid_x=opt.refine_grid)
            kernels[16] = kernels[16][:at] + (own,) + kernels[16][at + 1:]
    return layers


def head(layer, step, top_k=1):
    x = step["x"]
    if step["kind"] == "greedy":
        gap = opt.gap if opt.gap and top_k > 1 and layer.tilelang_head_halves else float("inf")
        found = V.project_head_greedy_pairs(layer, x, top_k=top_k, gap=gap)
        return found[1] if top_k > 1 else found[:, :2]
    found = V.project_head_coupled_pairs(layer, x, top_k=top_k, **{k: step[k] for k in ("expanded_idx_mapping", "temperature", "seeds", "pos")})
    return found[1] if top_k > 1 else found[:, :2]


def left(layer, step, top_k):
    """Columns after the first pass and columns read in full, of the layer's last call."""
    count = int(layer._tilelang_vocab_greedy_scratch[8].item())
    two = layer.tilelang_head_halves and not H.in_one_pass(len(step["x"]), top_k, bool(opt.gap) and top_k > 1 and step["kind"] == "greedy")
    return (count, int(layer._tilelang_vocab_halves_scratch.next_count.item())) if two else (count, count)


def joined(steps, rows):
    """Neighbouring steps of one label put together until they hold ``rows`` rows (sampled ones only with equal requests)."""
    out, open_ = [], {}
    for s in steps:
        key = s["kind"], s["label"]
        if s["kind"] == "sampled":
            key += (tuple(s["temperature"].tolist()), tuple(s["seeds"].tolist()))
        held = open_.get(key)
        open_[key] = held = {k: torch.cat((held[k], v)) if held and k in ("x", "expanded_idx_mapping", "pos") else v for k, v in s.items()}
        if len(held["x"]) >= rows:
            out.append(open_.pop(key))
    return [dict(s, **{k: s[k][:rows] for k in ("x", "expanded_idx_mapping", "pos") if k in s}) for s in out]


flush = []


def timed(run):
    if not flush:
        flush.append(torch.empty(64 << 20, dtype=torch.uint8, device=D))
    flush[0].zero_()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record(); run(); end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) * 1e3


class Clock:
    """Times one kernel inside the head: events around its call, everything else as served."""

    def __init__(self):
        self.on, self.spans = False, []

    def wrap(self, name, kernel):
        def call(*args):
            if not self.on:
                return kernel(*args)
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record(); kernel(*args); end.record()
            self.spans.append((name, begin, end))
        return call


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.5)
    lo, hi = map(int, opt.rows.split("-"))
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    if opt.directions:
        steps = [s for s in steps if s["label"].startswith(opt.directions)]
    steps = joined(steps, opt.join) if opt.join else [s for s in steps if lo <= len(s["x"]) <= hi]
    for s in steps:
        for key in ("expanded_idx_mapping", "pos"):
            if key in s:
                s[key] = s[key].long()
        s.update({k: v.to(D).contiguous() for k, v in s.items() if torch.is_tensor(v)})
    old, new = load_layers()
    clock = Clock()
    if opt.parts:
        for tile, kernels in list(new.tilelang_vocab_greedy.items()):
            names = ("norm", "first", "cut", "compact", "full", "finish")
            new.tilelang_vocab_greedy[tile] = tuple(clock.wrap(n, k) for n, k in zip(names, kernels)) + kernels[6:]
        new._tilelang_vocab_halves_kernels = {
            name: clock.wrap("second" if isinstance(name, int) else name if isinstance(name, str) else "both", k) for name, k in new._tilelang_vocab_halves_kernels.items()}
    groups = defaultdict(list)
    for s in steps:
        groups[s["kind"], next(b for b in BANDS if len(s["x"]) <= b[1])].append(s)
    differ, alone, out = 0, 0, dict(options=vars(opt), cases=[])
    for (kind, band), got in sorted(groups.items()):
        for top_k in (1, 4):
            chosen = got[:: max(1, len(got) // opt.timed)][: opt.timed]
            counts, times = [], {"old": [], "new": []}
            for s in got if opt.check else chosen:
                a = head(old, s, top_k).clone(); full = left(old, s, top_k)[1]
                b = head(new, s, top_k).clone(); counts.append((full, *left(new, s, top_k)))
                if top_k > 1:  # asked for alone, the best token must be the first of the best four
                    alone += not (torch.equal(head(old, s, 1), a[:, [0, 4]]) and torch.equal(head(new, s, 1), a[:, [0, 4]]))
                if opt.gap and top_k > 1 and kind == "greedy":  # what ``best - value <= gap`` can see
                    seen, there = (t[:, :1] - t[:, :4] <= opt.gap for t in (a, b))
                    differ += not (torch.equal(seen, there) and torch.equal(a[:, :4][seen], b[:, :4][seen]) and torch.equal(a[:, 4:][seen], b[:, 4:][seen]))
                    continue
                differ += not torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
            for s in chosen:
                mine = {"old": [], "new": []}
                for repeat in range(opt.repeats + 1):
                    for name, layer in (("old", old), ("new", new))[:: 1 if repeat % 2 else -1]:
                        t = timed(lambda: head(layer, s, top_k))
                        if repeat:
                            mine[name].append(t)
                for name in mine:
                    times[name].append(statistics.median(mine[name]))
            parts = defaultdict(list)
            if opt.parts and kind == "greedy":
                clock.on = True
                for s in chosen:
                    for _ in range(3):
                        timed(lambda: head(new, s, top_k))
                clock.on = False
                for name, begin, end in clock.spans:
                    parts[name].append(begin.elapsed_time(end) * 1e3)
                clock.spans.clear()
            saved = sorted(p - q for p, q in zip(times["old"], times["new"]))
            mean = lambda i: round(statistics.fmean(c[i] for c in counts), 1)
            entry = dict(kind=kind, best=top_k, rows=band, steps=len(got), timed=len(chosen), old_us=round(statistics.fmean(times["old"]), 1),
                         new_us=round(statistics.fmean(times["new"]), 1), saved_us=round(statistics.fmean(saved), 1),
                         saved_p10_p90=[round(saved[int(len(saved) * q)], 1) for q in (0.1, 0.9)], slower=sum(v < 0 for v in saved),
                         full_old=mean(0), after_first=mean(1), after_first_p90=sorted(c[1] for c in counts)[int(len(counts) * 0.9)], full_new=mean(2))
            if parts:
                entry["parts_us"] = {k: round(statistics.fmean(v), 1) for k, v in parts.items()}
            out["cases"].append(entry)
            print(json.dumps(entry), flush=True)
    out["differ"], out["alone_differs"] = differ, alone
    print("steps", len(steps), "compared steps that differ", differ, "best token alone against first of four", alone, flush=True)
    json.dump(out, open(opt.out, "w"), indent=1)
    return differ + alone != 0


if __name__ == "__main__":
    sys.exit(main())
