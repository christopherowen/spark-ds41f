"""The whole head on captured steps: today's 8-bit pass against the two halves, in alternating pairs with a cold L2 cache.

    bench.py OUT.json [--first TILE:JSON] [--second TILE:JSON] [--refine-grid N] [--rows LO-HI] [--parts] [--check]

--first, --second and --refine-grid try other kernel settings; --parts also times each kernel alone; --check compares every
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
opt = ask.parse_args()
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
        found = V.project_head_greedy_pairs(layer, x, top_k=top_k)
        return found[1] if top_k > 1 else found[:, :2]
    return V.project_head_coupled_pairs(layer, x, **{k: step[k] for k in ("expanded_idx_mapping", "temperature", "seeds", "pos")})[:, :2]


def left(layer):
    """Columns after the first pass and columns read in full, of the layer's last call."""
    count = int(layer._tilelang_vocab_greedy_scratch[8].item())
    return (count, int(layer._tilelang_vocab_halves_scratch.next_count.item())) if layer.tilelang_head_halves else (count, count)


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
    steps = [s for s in steps if lo <= len(s["x"]) <= hi]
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
            name: clock.wrap("second" if isinstance(name, int) else name, k) for name, k in new._tilelang_vocab_halves_kernels.items()}
    groups = defaultdict(list)
    for s in steps:
        groups[s["kind"], next(b for b in BANDS if len(s["x"]) <= b[1])].append(s)
    differ, out = 0, dict(options=vars(opt), cases=[])
    for (kind, band), got in sorted(groups.items()):
        for top_k in (1, 4) if kind == "greedy" else (1,):
            chosen = got[:: max(1, len(got) // opt.timed)][: opt.timed]
            counts, times = [], {"old": [], "new": []}
            for s in got if opt.check else chosen:
                a = head(old, s, top_k).clone(); full = left(old)[1]
                b = head(new, s, top_k).clone(); counts.append((full, *left(new)))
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
    out["differ"] = differ
    print("steps", len(steps), "compared steps that differ", differ, flush=True)
    json.dump(out, open(opt.out, "w"), indent=1)
    return differ != 0


if __name__ == "__main__":
    sys.exit(main())
