"""The whole head on captured steps: today's against the two halves, in alternating pairs with a cold L2 cache.

    bench.py OUT.json [REFINE_GRID]

Every step is checked: the pairs of both must have the same bits. Exit 0 if they all do."""
import json, os, statistics, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

import two_pass
from spark_ds41.tilelang import vocab

BANDS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 127))
TIMED, REPEATS, D = 40, 5, "cuda"


def load_layer():
    snapshot = Path(os.environ["DS41F_SNAPSHOT"])
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(k for k in ("head.weight", "lm_head.weight") if k in files)
    with safe_open(snapshot / files[name], framework="pt", device=D) as f:
        weight = f.get_tensor(name).bfloat16()
    tables = two_pass.build_tables(weight)
    packed = vocab.pack_bf16_weight(weight)
    layer = SimpleNamespace(
        weight=packed.values, weight_exception_rows=packed.exception_rows, weight_exception_entries=packed.exception_entries,
        weight_row_offsets=packed.row_offsets, packed_bf16_in_features=weight.shape[1],
        packed_bf16_exponent_base=packed.exponent_base, tilelang_vocab_dtype=torch.float32)
    vocab.prepare_packed_head(layer, torch.float32)
    return layer, tables


def main():
    torch.set_grad_enabled(False)
    steps = [s for p in sorted(Path("/head-inputs").glob("steps-*.pt")) for s in torch.load(p, weights_only=True)]
    layer, tables = load_layer()
    head = two_pass.TwoPassHead(layer, tables, refine_grid=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=D)

    def runs(step):
        x = step["x"].to(D)
        if step["kind"] == "greedy":
            return {"today": lambda: vocab.project_head_greedy_pairs(layer, x), "two": lambda: head.greedy(x),
                    "today4": lambda: vocab.project_head_greedy_pairs(layer, x, top_k=4)[1], "two4": lambda: head.greedy(x, top_k=4)[1]}
        state = {k: step[k].to(D) for k in ("expanded_idx_mapping", "temperature", "seeds", "pos")}
        state["expanded_idx_mapping"] = state["expanded_idx_mapping"].long().contiguous()
        state["pos"] = state["pos"].long().contiguous()
        return {"today": lambda: vocab.project_head_coupled_pairs(layer, x, **state), "two": lambda: head.sampled(x, **state)}

    differ, left = 0, defaultdict(list)
    for step in steps:
        r = runs(step)
        band = next(b for b in BANDS if len(step["x"]) <= b[1])
        for a, b in (("today", "two"), ("today4", "two4")):
            if a not in r:
                continue
            one = r[a]().clone()
            full = int(layer._tilelang_vocab_greedy_scratch[8].item())
            two = r[b]().clone()
            width = 2 if a == "today" else one.shape[1]
            differ += not torch.equal(one[:, :width].contiguous().view(torch.int32), two[:, :width].contiguous().view(torch.int32))
            left[step["kind"] + b[3:], band].append((full, int(head.after_first.item()), int(head.after_second.item())))
    print("steps", len(steps), "steps that differ", differ, flush=True)
    out = dict(steps=len(steps), differ=differ, cases=[])
    groups = defaultdict(list)
    for step in steps:
        groups[step["kind"], next(b for b in BANDS if len(step["x"]) <= b[1])].append(step)
    for (kind, band), got in sorted(groups.items()):
        chosen = got[:: max(1, len(got) // TIMED)][:TIMED]
        times = defaultdict(list)
        for step in chosen:
            r = runs(step)
            pairs = [("today", "two")] + ([("today4", "two4")] if "two4" in r else [])
            for a, b in pairs:
                mine = {a: [], b: []}
                for repeat in range(REPEATS + 1):
                    for name in (a, b) if repeat % 2 else (b, a):
                        flush.zero_()
                        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        begin.record(); r[name](); end.record()
                        torch.cuda.synchronize()
                        if repeat:
                            mine[name].append(begin.elapsed_time(end) * 1e3)
                for name in mine:
                    times[name].append(statistics.median(mine[name]))
        for a, b, case in (("today", "two", kind), ("today4", "two4", kind + "4")):
            if a not in times:
                continue
            rows_left = left[case, band]
            saved = [p - q for p, q in zip(times[a], times[b])]
            entry = dict(case=case, rows=band, steps=len(rows_left), timed=len(chosen), today_us=round(statistics.fmean(times[a]), 1),
                         two_us=round(statistics.fmean(times[b]), 1), saved_us=round(statistics.fmean(saved), 1),
                         saved_p10=round(sorted(saved)[len(saved) // 10], 1), slower=sum(s < 0 for s in saved),
                         full_today=round(statistics.fmean(l[0] for l in rows_left), 1),
                         after_first=[round(statistics.fmean(l[1] for l in rows_left)), sorted(l[1] for l in rows_left)[int(len(rows_left) * 0.9)]],
                         full_two=round(statistics.fmean(l[2] for l in rows_left), 1))
            out["cases"].append(entry)
            print(json.dumps(entry), flush=True)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    return differ != 0


sys.exit(main())
