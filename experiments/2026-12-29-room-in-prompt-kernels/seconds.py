"""usage: seconds.py FOLDER   How many seconds of a long prompt go away if a kernel gets faster, and how many the reads from the drive hide.
FOLDER holds kernels.tsv.gz, kernels-layers.jsonl and kernels-probe.json of experiments/2026-12-29-gap-to-the-candidate (one 120,000-token prompt on one Spark).
Two bounds. "At most": every second of GPU time counts. "At least": inside a layer's experts, from the router to the join, every idle time of the GPU above 0.2 ms is a wait for the drive that ends at the
same moment as before; what is saved before such a wait only makes the wait longer. Outside the experts nothing waits for the drive, so there everything counts in both."""
import collections, gzip, json, sys
d = sys.argv[1]
rows = [l.rstrip("\n").split("\t") for l in gzip.open(d + "/kernels.tsv.gz", "rt")]
probe = json.load(open(d + "/kernels-probe.json"))[0]
wall = probe["wall"]; stop = wall + probe["seconds"]
K = sorted((float(r[1]), float(r[2]) / 1e6, r[-1]) for r in rows if r[0] == "kernel")
K = [k for k in K if wall <= k[0] < stop]
starts, before = [], None
for t, layer in map(json.loads, open(d + "/kernels-layers.jsonl")):
    if wall <= t <= stop and layer < 40:
        if before is None or (layer < 5 and before > 14): starts.append(t)
        before = layer
cuts = [(a, b) for a, b in zip(starts, starts[1:] + [stop]) if b - a > 1]
part, moe, after = [], False, 0
for _, _, n in K:                                   # the places as in kernels_split.py
    if n.startswith(("ws_gate_up", "moe_w")): moe = True
    q = "rest"
    if n.startswith("moe_combine"): q, moe = "experts: join", False
    elif n.startswith(("ws_gate_up", "moe_w")): q = "experts: gate and up"
    elif n.startswith("moe_grouped"): q = "experts: down"
    elif n.startswith("copy_valid"): q = "experts: copy of result rows"
    elif n.startswith(("moe_", "gemm_bf16_kernel")): q = "experts: router and dispatch"
    elif n.startswith("sparse_mla"): q, after = "attention itself", 1
    elif n.startswith("gemm_mxfp8_grouped"): q, after = "output projection, first half (wo_a)", 2
    elif n.startswith(("gemm_mxfp8_kernel", "activation")):
        if moe: q = "shared experts"
        elif after == 2: q, after = "output projection, second half (wo_b)", 0
        else: q = "attention: query, key, value projections"
    elif n.startswith(("indexer", "rope", "cache_writer", "compress", "norm_forward", "per_token", "metadata")): q = "attention: index, rotation, norms, cache"
    elif n.startswith("mhc"): q = "residual streams (mHC)"
    elif n.startswith("engram"): q = "Engram"
    part.append(q)

def replay(want, least=2e-4):
    """Seconds saved in each pass if the kernels of `want` took no time."""
    saved = [0.0] * (len(cuts) + 1); kept = 0.0; end = K[0][0]; inside = False
    for (t, sec, n), q in zip(K, part):
        j = next((j for j, (a, b) in enumerate(cuts) if a <= t < b), len(cuts))
        if inside and t - end > least: kept -= min(kept, t - end)
        if n.startswith("moe_topk_gate"): saved[j] += kept; kept, inside = 0.0, True
        own = max(0.0, t + sec - max(t, end))
        if q == want: kept += own
        end = max(end, t + sec)
        if n.startswith("moe_combine"): saved[j] += kept; kept, inside = 0.0, False
        elif not inside: saved[j] += kept; kept = 0.0
    return saved

total = collections.defaultdict(float); end = 0.0
for (t, sec, _), q in zip(K, part):
    total[q] += max(0.0, t + sec - max(t, end)); end = max(end, t + sec)
print(f"| part | at most, s | at least, s | of it in pass {' / '.join(str(i + 1) for i in range(len(cuts)))} | a tenth less time: s |\n|---|---:|---:|---|---:|")
for q, s in sorted(total.items(), key=lambda x: -x[1]):
    low = replay(q)
    print(f"| {q} | {s:.2f} | {sum(low):.2f} | {' / '.join(f'{x:.2f}' for x in low[:len(cuts)])} | {sum(low) / 10:.2f} to {s / 10:.2f} |")
