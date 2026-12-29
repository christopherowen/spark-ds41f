#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT OUTDIR [compile]      NAME: copy15-1, copy24-2, ... or plain-1 (copy15's profile, no copying)
# Starts the engine with that commit's spark_ds41 and step_log.py in it, runs client.py, keeps the log and stops the engine. `compile`: a start
# that only compiles the kernels of this number of drafts; it may be stopped by the start's memory guard. node.sh has checked the rest.
set -uo pipefail
name=$1 commit=$2 only=${4:-}; out=$(realpath -m "$3")/$1
cd "$(git rev-parse --show-toplevel)" || exit 1
here=experiments/2026-12-29-copy-length tools=experiments/2026-12-28-pair-counts-by-row own=spark-ds41f-copy-length log=~/projects/spark-ds41f/cache/step-log
kind=${name%-*}; [[ $kind == plain ]] && kind=copy15 && plain=plain
profile=$here/$kind.json; [[ -e $profile ]] || { echo "no profile $profile"; exit 1; }
stop() { echo "$name: $*: nothing started"; exit 1; }
available() { awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo; }
mkdir -p "$out" $log cache/copy-length-kv && rm -rf cache/copy-length/arm && mkdir -p cache/copy-length/arm/vllm
sudo -n rm -f cache/copy-length-kv/kv_slots.bin  # every boot begins without saved conversations
git archive "$commit:packages/spark_ds41" spark_ds41 | tar -x -C cache/copy-length/arm || stop "the package of $commit"
docker run --rm --network none --entrypoint tar spark-ds41f:exp-candidate-91-r12 -C /opt/spark-ds41f/candidate/vllm -c vllm/tokenizers tests/tokenizers_ | tar -x -C cache/copy-length/arm/vllm \
    && patch -s -p1 -d cache/copy-length/arm/vllm < "$(ls experiments/2026-12-27-candidate-91/vllm-shared-vocabulary/0061-*.patch)" || stop "the tokenizer files"
python3 $here/add_step_log.py cache/copy-length/arm/spark_ds41 || stop "the step log"
echo "copy-length-$name" > $log/mode
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
for i in {1..300}; do (( $(available) > 110 )) && break; sleep 2; done
(( $(available) > 110 )) || stop "less than 110 GiB available"
drive() { sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "^temperature|Thermal Management" | tr -s ' \t' ' ' | tr '\n' ';'; echo; }  # it slows down when hot
{ date -u +%FT%TZ; hostname; uname -r; echo "scripts $(git rev-parse HEAD), engine $commit, profile $profile"; drive; } > "$out/summary.txt"
[[ -n $only ]] || python3 $tools/drive.py "$(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-*/engram-layer14-tp1-rank0-*.packed | head -1)" | tee -a "$out/summary.txt"
sudo -n python3 $tools/guard.py --container $own 2.5 40 > "$out/guard.txt" 2>&1 &
guard=$!
bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    # The arm has to act: the drafts a step may copy, as the engine was given them.
    got=$(docker inspect $own --format '{{json .Args}} {{json .Config.Cmd}}' | grep -oE 'max_drafts[^,}]{1,8}' | sort -u); echo "$got" >> "$out/summary.txt"
    [[ $got == *":${kind#copy}" ]] || { echo "the engine was started with $got, not with ${kind#copy}" | tee -a "$out/summary.txt"; code=1; }
    [[ $code != 0 || -n $only ]] || python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" ${plain:-} 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps $own > "$out/engine.log" 2>&1
grep -E "init engine|startup complete|memory_breakdown|global_slots|carve-out holds|Traceback|ERROR" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker rm $own >> "$out/stop.txt" 2>&1
[[ -e $log/copy-length-$name.pkl ]] && sudo -n mv "$log/copy-length-$name.pkl" "$out/steps.pkl" && sudo -n chown "$USER" "$out/steps.pkl"
rm -f $log/mode
drive >> "$out/summary.txt"
sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left  # it still waits if the engine did not start
cat "$out/guard.txt" >> "$out/summary.txt"
echo "$name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)"
[[ $code == 0 ]] && [[ -n $only || $(tail -1 "$out/client.txt" 2>/dev/null) == ok ]]
