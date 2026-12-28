"""Who holds the memory of a Spark that serves? Run as root on the node."""
import os, re, collections, subprocess, glob
mi = {l.split(":")[0]: int(l.split()[1]) / 1048576 for l in open("/proc/meminfo")}
print("meminfo GiB:", {k: round(v, 2) for k, v in mi.items() if v > .02 and k not in ("VmallocTotal", "CommitLimit", "Committed_AS")})
P = []
for p in glob.glob("/proc/[0-9]*"):
    try: roll = dict(re.findall(r"^(\w+):\s+(\d+) kB", open(p + "/smaps_rollup").read(), re.M)); cmd = open(p + "/cmdline").read().replace("\0", " ")[:90] or open(p + "/comm").read().strip()
    except Exception: continue
    if roll: P.append((int(roll["Pss"]) / 1048576, int(roll.get("Pss_Anon", 0)) / 1048576, int(roll.get("Pss_File", 0)) / 1048576, int(roll.get("Pss_Shmem", 0)) / 1048576, p, cmd))
P.sort(reverse=True); print("processes: Pss %.2f, anon %.2f, file %.2f, shmem %.2f GiB" % tuple(sum(x[i] for x in P) for i in range(4)))
for x in P[:9]: print("  %.2f anon %.2f file %.2f shmem %.2f  %s %s" % x)
for x in P[:3]:
    g = collections.Counter(); n = collections.Counter(); big = []; name = None; size = 0
    for l in open(x[4] + "/smaps"):
        m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \S+\s*(.*)$", l)
        if m: name = m[4] or "[anon]"; size = int(m[2], 16) - int(m[1], 16); continue
        if l.startswith("Pss:"):
            v = int(l.split()[1]) / 1024; k = "libraries " + os.path.basename(name) if name.startswith("/") and ".so" in name else ("other files " + os.path.basename(name) if name.startswith("/") else name); g[k] += v; n[k] += 1
            if name == "[anon]" and v > 24: big.append(round(v))
    print(x[4], x[5][:40]); print("   ", ", ".join("%s %.0f MiB (%d)" % (k, v, n[k]) for k, v in g.most_common(16))); print("    anonymous areas above 24 MiB:", sorted(big, reverse=True)[:60])
try:
    s = [l.split() for l in open("/proc/slabinfo").read().splitlines()[2:]]; s = sorted(((int(a[2]) * int(a[3]) / 1073741824, a[0]) for a in s), reverse=True); print("slab:", ", ".join("%s %.2f" % (b, a) for a, b in s[:10]))
except Exception as e: print(e)
print(subprocess.run("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; nvidia-smi -q -d MEMORY | grep -E 'Total|Reserved|Used|Free' | head -8; lsmod | sort -k2 -n -r | head -4; cat /proc/buddyinfo", shell=True, capture_output=True, text=True).stdout)
