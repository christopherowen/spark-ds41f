#!/usr/bin/env bash
# Every fault of the GPU on ordinary memory on one node, beside an engine that somebody else starts and stops. Run it on every node of a serving group
# before the engine starts; it changes nothing in the engine, its profile or its container.
#   trace-node.sh OUTDIR SECONDS        until SECONDS have passed or OUTDIR/stop exists, at most 3 hours
# Needs sudo for bpftrace and /proc, driver 580.196.07 (the offsets in gpu_ranges.bt). Results in OUTDIR: gpu-ranges.txt (faults, and the host memory
# that the driver pinned), PID.smaps (each GPU process's memory, every 20 s, the last one stays), locked.txt (what was locked at each look), summary.txt (ranges.py: faults by range of memory).
set -uo pipefail
out=${1:?OUTDIR} seconds=${2:?SECONDS} here=$(cd "$(dirname "$0")" && pwd)
(( seconds <= 10800 )) || { echo "at most 3 hours"; exit 2; }
[[ $(modinfo -F version nvidia) == 580.196.07 ]] || { echo "gpu_ranges.bt has the offsets of driver 580.196.07"; exit 2; }
sudo -n true || exit 2
mkdir -p "$out"; rm -f "$out/stop"
sudo -n timeout --signal=INT "$seconds" bpftrace "$here/gpu_ranges.bt" > "$out/gpu-ranges.txt" 2>&1 & tracer=$!
finish() { sudo -n pkill -INT -P $tracer 2> /dev/null; wait $tracer; python3 "$here/ranges.py" "$out" > "$out/summary.txt"; cat "$out/summary.txt"; }
trap finish EXIT
until grep -q "^Attaching" "$out/gpu-ranges.txt"; do kill -0 $tracer 2> /dev/null || exit 1; sleep 0.2; done
echo "$(date -u +%T) $(hostname) tracing"
until [[ -e $out/stop ]] || ! kill -0 $tracer 2> /dev/null; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2> /dev/null | tr -dc '0-9\n' | sort -u); do
        { echo "name $(tr '\0' ' ' < /proc/"$p"/cmdline | cut -c1-80)"; sudo -n cat /proc/"$p"/smaps; } > "$out/smaps.part" 2> /dev/null && mv "$out/smaps.part" "$out/$p.smaps"
        # Of every mapping of 8 MiB and more: KiB in memory and KiB locked now. Memory that comes and goes shows only here.
        awk -v t="$(date +%T)" -v p="$p" '/^[0-9a-f]+-[0-9a-f]+ /{m = $1} /^Size:/{s = $2} /^Rss:/{r = $2} /^Locked:/{if (s >= 8192 && r) print t, p, m, r, $2}' "$out/$p.smaps" >> "$out/locked.txt"
    done
    for _ in {1..20}; do [[ -e $out/stop ]] && break; sleep 1; done
done
