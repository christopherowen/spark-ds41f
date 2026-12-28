#!/usr/bin/env bash
# One timed boot on this node: arm.sh NAME STEP GROUPS OUTDIR   (STEP: a name in steps.txt)
# Unpacks the step's spark_ds41, starts the engine, runs timed.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 step=$2 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-better-draft-choice
declare -A commit; while read -r key value _; do commit[$key]=$value; done < $here/steps.txt
source=${commit[$step]:?unknown step $step}
mkdir -p "$out" cache/better-drafts-kv
sudo -n rm -f cache/better-drafts-kv/kv_slots.bin
rm -rf cache/better-drafts && mkdir -p cache/better-drafts/spark_ds41
git archive "$source:packages/spark_ds41/spark_ds41" | tar -x -C cache/better-drafts/spark_ds41 || exit 1
if [[ -n ${STEPLOG:-} ]]; then # when each step began and what the pool had read by then, for boots that look for a cause
    patch -s -d cache/better-drafts/spark_ds41 -p4 < $here/step_log.patch && rm -f cache/better-drafts-steps.jsonl || exit 1
fi
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; docker ps; exit 1; }
if docker container inspect spark-ds41f > /dev/null 2>&1; then docker logs --timestamps spark-ds41f > "$out/replaced-container.log" 2>&1; fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; hostname; echo "step $step, spark_ds41 of $source"; journalctl -u fstrim --since "-1 hour" -q --no-pager | tail -1; } > "$out/summary.txt"
bin/spark --cluster-config "$here/tp1.json" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/cache.py spec_decode/adaptive_verification.py; do
        docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-16
        sha256sum cache/better-drafts/spark_ds41/$file | cut -c1-16
    done | xargs >> "$out/summary.txt"
    timeout 1700 python3 "$here/timed.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|init engine|startup complete|memory_breakdown|global_slots|Traceback|Error" "$out/engine.log" | cut -c1-600 | tail -14 >> "$out/summary.txt"
grep MemAvailable /proc/meminfo >> "$out/summary.txt"
bin/spark --cluster-config "$here/tp1.json" cluster stop --apply > "$out/stop.txt" 2>&1
[[ -n ${STEPLOG:-} ]] && mv cache/better-drafts-steps.jsonl "$out/steps.jsonl"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
