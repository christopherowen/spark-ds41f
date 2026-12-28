#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT|here GROUPS OUTDIR
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine. Needs SONAR.
# PROFILE=drive.json|chunks.json|both.json: the change's settings. MARKS=1: the GPU's waits in each chunk, and what is read ahead and used in each layer (slower, not for timing).
set -uo pipefail
name=$1 version=$2 groups=$3; out=$(realpath -m "$4")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-prompt-stack profile=$here/${PROFILE:-engine.json}
[[ $version == here ]] && version=HEAD
rm -rf cache/stack/engine && mkdir -p "$out" cache/stack/engine cache/stack-kv
sudo -n rm -f cache/stack-kv/kv_slots.bin
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/stack/engine || exit 1
if [[ -n ${MARKS:-} ]]; then  # the second patch fits versions with 2026-12-28-prompt-gaps
    patch -s -p1 -d cache/stack/engine < "$here/marks.patch" --dry-run > /dev/null && marks=marks.patch || marks=marks-gaps.patch
    patch -s -p1 -d cache/stack/engine < "$here/$marks" || exit 1
fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
health() {  # the drive slows itself down when it gets hot
    echo "$1: $(sudo -n nvme smart-log /dev/nvme0n1 | awk -F: '/^temperature|Trans Count|Total Time/{gsub(/[ \t]+/, " "); printf "%s;", $0}') gpu $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
}
{ date -u +%FT%TZ; health before; hostname; git rev-parse HEAD "$version"; echo "profile $profile marks ${MARKS:-no}"; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    PYTHONPATH=${SONAR:?} python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
health after >> "$out/summary.txt"
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "\[prompt_(gpu|mem)\]" "$out/engine.log" | cut -c1-1200 >> "$out/summary.txt"
grep -E "init engine|startup complete|memory_breakdown|global_slots|prompt_memory\]|stay without memory|KV cache size" "$out/engine.log" | cut -c1-420 | tail -16 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
