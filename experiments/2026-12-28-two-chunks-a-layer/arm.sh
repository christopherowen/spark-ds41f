#!/usr/bin/env bash
# One boot on this node: arm.sh NAME base|change|base-marks|change-marks GROUPS OUTDIR
# Starts the engine, runs client.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-two-chunks-a-layer
profile=$here/$2.json
mkdir -p "$out" cache/two-chunks-kv
sudo -n rm -f cache/two-chunks-kv/kv_slots.bin
BASE=3110838d417  # the arm `base`: candidate-91 r10
rm -rf cache/two-chunks && mkdir -p cache/two-chunks/base
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/two-chunks/base || exit 1
if [[ $2 == *-marks ]]; then
    mkdir -p "cache/two-chunks/$2"
    commit=$BASE; [[ $2 == base-marks ]] || commit=HEAD
    git archive "$commit:packages/spark_ds41/spark_ds41" | tar -x -C "cache/two-chunks/$2" || exit 1
    patch -s -p4 -d "cache/two-chunks/$2" < experiments/2026-12-27-one-spark-limits/gpu-marks.patch || exit 1
fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; git rev-parse HEAD; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    PYTHONPATH=${SONAR:?} python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -F "[prompt_gpu]" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
grep -E "init engine|startup complete|memory_breakdown|global_slots|prompt_memory\]|stay without memory|KV cache size" "$out/engine.log" | cut -c1-420 | tail -16 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
