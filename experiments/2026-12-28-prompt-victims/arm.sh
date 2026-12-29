#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT OUTDIR [prepare]
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine. `prepare`: a start that only
# writes one Spark's Engram rows. GROUPS_OF_CLIENT=copies: only the copying requests. node.sh has checked the hold, the disk and the node map.
set -uo pipefail
name=$1 commit=$2 only=${4:-}; out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)" || exit 1
here=experiments/2026-12-28-prompt-victims tools=experiments/2026-12-28-pair-counts-by-row profile=${PROFILE:-$here/engine.json} own=spark-ds41f-prompt-victims
stop() { echo "$name: $*: nothing started"; exit 1; }
available() { awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo; }
mkdir -p "$out" cache/prompt-victims-kv && rm -rf cache/prompt-victims/engine && mkdir -p cache/prompt-victims/engine
sudo -n rm -f cache/prompt-victims-kv/kv_slots.bin  # every boot begins without saved conversations
git archive "$commit:packages/spark_ds41/spark_ds41" | tar -x -C cache/prompt-victims/engine || stop "the package of $commit"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
for i in {1..300}; do (( $(available) > 110 )) && break; sleep 2; done
(( $(available) > 110 )) || stop "less than 110 GiB available"
drive() { sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "^temperature|Thermal Management" | tr -s ' \t' ' ' | tr '\n' ';'; echo; }  # it slows down when hot
{ date -u +%FT%TZ; hostname; uname -r; echo "scripts $(git rev-parse HEAD), engine $commit"; drive; } > "$out/summary.txt"
[[ -n $only ]] || python3 $tools/drive.py "$(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/engram-layer14-tp1-rank0-*.packed | head -1)" | tee -a "$out/summary.txt"
sudo -n python3 $tools/guard.py --container $own 2.5 40 > "$out/guard.txt" 2>&1 &
guard=$!
bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/cache.py expert_slots/_reader.c model/model_state.py; do
        [[ $(docker exec $own sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-16) == $(git show "$commit:packages/spark_ds41/spark_ds41/$file" | sha256sum | cut -c1-16) ]] || { echo "the engine does not run $commit's $file" | tee -a "$out/summary.txt"; code=1; }
    done
    [[ $code != 0 || -n $only ]] || python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" ${GROUPS_OF_CLIENT:-} 2>&1 | tee "$out/client.txt"
    nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader >> "$out/summary.txt"
fi
docker logs --timestamps $own > "$out/engine.log" 2>&1
grep -E "init engine|startup complete|memory_breakdown|global_slots|KV cache size|Traceback|ERROR" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker rm $own >> "$out/stop.txt" 2>&1
drive >> "$out/summary.txt"
sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left  # it still waits if the engine did not start
cat "$out/guard.txt" >> "$out/summary.txt"
echo "$name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)"
[[ $code == 0 ]] && [[ -n $only || $(tail -1 "$out/client.txt" 2>/dev/null) == ok ]]
