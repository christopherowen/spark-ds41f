#!/usr/bin/env bash
# One boot on this node: arm.sh NAME STEP GROUPS OUTDIR   (STEP: a name in steps.txt; STEPLOG=1 also logs when each step began and what the pool had read)
# Unpacks the step's spark_ds41, starts the engine, runs the client, keeps the log and the drive's heat counters, stops the engine.
set -uo pipefail
name=$1 step=$2 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-draft-price
client=experiments/2026-12-28-start-kernels-before-reads/client.py
source=$(awk -v s="$step" '$1==s{print $2}' $here/steps.txt); [[ -n $source ]] || { echo "unknown step $step"; exit 1; }
drive() { sudo -n nvme smart-log /dev/nvme0 | grep -E "^temperature|Thermal Management" | tr -s ' \t' ' ' | xargs -d '\n' echo "drive $1:"; }
mkdir -p "$out" cache/draft-price-kv
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; docker ps; exit 1; }
rm -f cache/draft-price-kv/kv_slots.bin 2>/dev/null || sudo -n rm -f cache/draft-price-kv/kv_slots.bin
rm -rf cache/draft-price && mkdir -p cache/draft-price/spark_ds41
git archive "$source:packages/spark_ds41/spark_ds41" | tar -x -C cache/draft-price/spark_ds41 || exit 1
log=~/projects/spark-ds41f/cache/better-drafts-steps.jsonl
[[ -z ${STEPLOG:-} ]] || { patch -s -d cache/draft-price/spark_ds41 -p4 < $here/step_log.patch && sudo -n rm -f "$log"; } || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; hostname; uname -r; echo "step $step, spark_ds41 of $source"; drive before; } > "$out/summary.txt"
bin/spark --cluster-config "$here/tp1.json" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/cache.py spec_decode/adaptive_verification.py; do
        docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-16
        sha256sum cache/draft-price/spark_ds41/$file | cut -c1-16
    done | xargs >> "$out/summary.txt"
    timeout 1700 python3 "$client" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
drive after >> "$out/summary.txt"
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|init engine|startup complete|memory_breakdown|global_slots|Traceback|Error" "$out/engine.log" | cut -c1-600 | tail -14 >> "$out/summary.txt"
grep MemAvailable /proc/meminfo >> "$out/summary.txt"
bin/spark --cluster-config "$here/tp1.json" cluster stop --apply > "$out/stop.txt" 2>&1
[[ -z ${STEPLOG:-} ]] || sudo -n mv "$log" "$out/steps.jsonl"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
exit $code
