#!/usr/bin/env bash
# One recording on this node: arm.sh MODE OUTDIR   (MODE: natural or all, see route_log.py in the patch)
# Unpacks r8 with the recording patch, starts the engine, runs client.py, keeps the log, stops the engine.
set -uo pipefail
mode=$1 out=$2/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-draft-price-by-experts
profile=$here/record.json
BASE=ffd36541335  # candidate-91 r8
mkdir -p "$out" cache/draft-price-kv cache/route-log
rm -rf cache/draft-price && mkdir -p cache/draft-price/spark_ds41
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/draft-price/spark_ds41 || exit 1
patch -s -d cache/draft-price/spark_ds41 -p4 < $here/route_log.patch || exit 1
echo "$mode" > cache/route-log/mode
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
t0=$(date +%s.%N)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape 2>&1 |
    while IFS= read -r line; do echo "$(date +%s.%N | cut -c1-14) $line"; done > "$out/start.txt"
code=${PIPESTATUS[0]}
echo "start exit $code after $(echo "$(date +%s.%N) - $t0" | bc) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "startup complete|memory_breakdown|KV cache size|total_slots|expert_pool_timing|ERROR|Traceback" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
sha256sum cache/route-log/*.pkl | tee -a "$out/summary.txt"
echo "arm $mode done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
