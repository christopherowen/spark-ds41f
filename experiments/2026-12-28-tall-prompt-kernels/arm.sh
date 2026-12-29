#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT|here GROUPS OUTDIR
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine. Needs SONAR.
set -uo pipefail
name=$1 version=$2 groups=$3; out=$(realpath -m "$4")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-tall-prompt-kernels profile=$here/engine.json
[[ $version == here ]] && version=HEAD
rm -rf cache/tall/engine && mkdir -p "$out" cache/tall/engine cache/tall-kv
sudo -n rm -f cache/tall-kv/kv_slots.bin
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/tall/engine || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; hostname; git rev-parse HEAD "$version"; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    PYTHONPATH=${SONAR:?} python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "init engine|startup complete|memory_breakdown|global_slots|prompt_memory\]|stay without memory|KV cache size" "$out/engine.log" | cut -c1-420 | tail -16 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
