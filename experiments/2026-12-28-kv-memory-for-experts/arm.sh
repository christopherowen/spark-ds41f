#!/usr/bin/env bash
# One boot on this node: arm.sh NAME PROFILE GROUPS OUTDIR
# Starts the engine, runs client.py, keeps the log and stops the engine. The profile `base` runs
# candidate-91 r10's spark_ds41, every other one the checked-out one.
set -uo pipefail
name=$1 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-kv-memory-for-experts
profile=$here/$2.json
mkdir -p "$out" cache/kv-memory-kv
sudo -n rm -f cache/kv-memory-kv/kv_slots.bin
BASE=${BASE:-3110838d417}  # candidate-91 r10
rm -rf cache/kv-memory && mkdir -p cache/kv-memory/{base,change}
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/kv-memory/base || exit 1
git archive "HEAD:packages/spark_ds41/spark_ds41" | tar -x -C cache/kv-memory/change || exit 1
if [[ -n ${WATCH:-} ]]; then  # a survey: which blocks are in use, written to kv-watch.jsonl
    for tree in base change; do patch -s -d cache/kv-memory/$tree -p4 < $here/kv_watch.patch || exit 1; done
fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; git rev-parse HEAD; } > "$out/summary.txt"
t0=$(date +%s)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code after $(( $(date +%s) - t0 )) s" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
[[ -n ${WATCH:-} ]] && cp cache/kv-memory-kv/kv-watch.jsonl "$out/"
grep -E "startup complete|memory_breakdown|KV cache|expert slots|prompt_memory|without memory|expert_pool_timing|reempt|ERROR|Traceback" "$out/engine.log" | cut -c1-420 | tail -40 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
