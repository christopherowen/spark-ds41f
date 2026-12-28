#!/usr/bin/env bash
# One boot of one arm on this node: arm.sh NAME ARM GROUPS OUTDIR
# Starts the engine, times the start, runs client.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-27-one-spark-limits
profile=$here/$2.json
mkdir -p "$out"
BASE=0bf3e1ad14b
copies=cache/one-spark-limits
mkdir -p cache/one-spark-limits-kv
rm -rf "$copies" && mkdir -p "$copies/base" "$copies/marks" "$copies/live-blocks"
for copy in base marks live-blocks; do
    git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C "$copies/$copy" || exit 1
done
patch -s "$copies/marks/expert_slots/cache.py" "$here/gpu-marks.patch" || exit 1
patch -s -p1 -d "$copies/marks" < "$here/prompt-memory.patch" || exit 1
patch -s -p1 -d "$copies/live-blocks" < "$here/live-blocks.patch" || exit 1
mkdir -p "$copies/start-marks"
git archive HEAD:packages/spark_ds41/spark_ds41 | tar -x -C "$copies/start-marks" || exit 1
patch -s -p1 -d "$copies/start-marks" < "$here/start-marks.patch" || exit 1
t0=$(date +%s.%N)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code after $(echo "$(date +%s.%N) - $t0" | bc) s" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    PYTHONPATH=${SONAR:?} python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "Loading weights took|Direct loader: weights|expert disk cache stats|stay unread|Prepared expert file|init engine|startup complete|prompt_gpu|prompt_memory|live_blocks|memory_breakdown" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
head -1 "$out/engine.log" | cut -c1-31 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
