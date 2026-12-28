"""usage: blocks.py CHECK.json KERNELS_DIR [PAIRS_DIR...]   Kernels whose registers let another number of blocks run on an SM with the directive.

An SM has 65,536 registers of 32 bits, given out eight a thread. The cached host source passes the block size at the end of the launch
arguments, before the bytes of shared memory if there are any. Shared memory can allow fewer blocks than the registers do: that is not counted. With results of mma_pairs.py, prints the times beside each."""
import glob, json, re, statistics, sys

check, kernels = json.load(open(sys.argv[1])), sys.argv[2]
times = {}
for path in [p for d in sys.argv[3:] for p in glob.glob(f"{d}/**/pairs-*.json", recursive=True)]:
    for case in json.load(open(path))["cases"]:
        for state, t in (case.get("time") or {}).items():
            times.setdefault(case["json_key"][1], {}).setdefault(state, []).append(t["faster_pct"])
fits = lambda registers, threads: 65536 // (threads * (registers + 7 & ~7))
rows = []
for row in check:
    if not row.get("changed"):
        continue
    last = re.findall(r"stack_ffi_any\)\[(\d+)\]\.v_int64\) = \(\(int64_t\)(\d+)\)", open(f"{kernels}/{row['key']}/host_kernel.cu").read())
    if not last:
        continue
    last = {int(i): int(v) for i, v in last}
    end = max(last)
    if last.get(end - 1) == last.get(end - 2) == 1:  # threads in x, y and z, then shared memory
        threads, shared = last.get(end - 3, 0), last[end]
    else:
        threads, shared = (last.get(end - 2, 0) if last.get(end - 1) == last[end] == 1 else last[end]), 0
    (r0, s0), (r1, s1) = row["registers_stack"]
    if threads < 8 or not r0:
        continue
    b0, b1 = fits(r0, threads), fits(r1, threads)
    rows.append((b1 - b0, row["name"], row["config"], threads, r0, r1, b0, b1, s1 - s0, shared, times.get(row["config"], {})))
print(f"{len(rows)} changed kernels; fewer blocks fit: {sum(r[0] < 0 for r in rows)}, more: {sum(r[0] > 0 for r in rows)}, new stack: {sum(r[8] > 0 for r in rows)}")
for d, name, config, threads, r0, r1, b0, b1, stack, shared, t in sorted(rows, key=lambda r: (r[0] / r[6] if r[6] else 0, r[1])):
    if (d or stack) and t:
        print(f"{name[:44]:44s} {config} threads {threads:4d} registers {r0:3d} -> {r1:3d} blocks {b0:3d} -> {b1:3d} stack {stack:+d} shared {shared:6d}  " +
              "  ".join(f"{s} {statistics.median(v):+.1f}%" for s, v in t.items()))
