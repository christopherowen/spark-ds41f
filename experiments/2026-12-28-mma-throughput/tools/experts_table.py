"""The README's table of expert kernels: experts_table.py PAIRS_JSON...   Steps (up to 64 rows) are read warm, prompts cold."""
import collections
import gzip
import json
import re
import sys

NAMES = (  # what a maker's call is in the table, first match
    (r"^w13_fused_swiglu_1bit", "Gate and up, 1-bit scales, block of 16"), (r"^w2_fused_combine_1bit", "Down and combine, 1-bit scales, block of 16"),
    (r"^_build_moe_ws_gate_up_fused_96\(.*block_M=(\d+)", "Gate and up, block of {}"), (r"^moe_w2_l2_ticket_band", "Down by ticket"),
    (r"^_grouped_fp8_fp4_gemm\(\d+, \d+, 1, False, (\d+),.*strip_N", "Down, block of {}, strips"),
    (r"^_grouped_fp8_fp4_gemm\(\d+, \d+, 1, False, (\d+),.*n_bands", "Down, block of {}, bands"), (r"^_grouped_fp8_fp4_gemm\(\d+, \d+, 1, False, (\d+)", "Down, block of {}"))
values, order = collections.defaultdict(list), []
for path in sys.argv[1:]:
    data = json.load(gzip.open(path) if path.endswith(".gz") else open(path))
    for case in data["cases"]:
        name, config, shapes = case["json_key"]
        call = data["configs"][config].get("call", "")
        found = next(((m, label) for pattern, label in NAMES if (m := re.search(pattern, call))), None)
        if not case.get("time") or not found:
            continue
        label = found[1].format(*found[0].groups())
        width = {"576": "four", "1152": "four", "2304": "one", "4608": "one"}[next(w for w in re.findall(r"\d+", call.split("(", 1)[1])[:2] if w != "5120")]
        steps = "1-bit" in label and shapes[0][0] <= (64 * 6 * 16 if label.startswith("Down") else 64)  # down: tile rows, 16 for each of a row's 6 experts
        time = case["time"]["warm" if steps else "cold"]
        values[label + (", steps" if steps else ", prompts"), width].append((time["faster_pct"], time["without_us"], case["compared"], case["differs"]))
        order.append(label + (", steps" if steps else ", prompts"))
print("| Kernel | Four Sparks, % (launches) | One Spark, % (launches) |\n| --- | --- | --- |")
for label in sorted(dict.fromkeys(order), key=lambda x: (not x.endswith("steps"), x)):
    cells = []
    for width in ("four", "one"):
        found = values.get((label, width))
        gains = [v[0] for v in found or ()]
        cells.append(f"{min(gains):+.1f} to {max(gains):+.1f}, mean {sum(gains) / len(gains):+.2f} ({len(gains)})" if found else "not timed")
    print(f"| {label} | {cells[0]} | {cells[1]} |")
