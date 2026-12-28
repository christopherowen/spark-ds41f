#!/usr/bin/env bash
# One boot on this node: arm.sh NAME STEP[:CONSTANT=VALUE...] GROUPS OUTDIR   (STEP: see steps.txt)
# Unpacks the step's spark_ds41, starts the engine, runs the client, keeps the log and stops the engine.
set -uo pipefail
name=$1 step=$2 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-send-guesses-well
profile=$here/${PROFILE:-tp1.json} # tp1-spark-0014.json on that node
client=experiments/2026-12-28-start-kernels-before-reads/client.py
declare -A commit; while read -r key value _; do commit[$key]=$value; done < $here/steps.txt
IFS=: read -r -a parts <<< "$step"
source=${commit[${parts[0]}]:?unknown step $step}
mkdir -p "$out" cache/send-guesses-kv
sudo -n rm -f cache/send-guesses-kv/kv_slots.bin
rm -rf cache/send-guesses && mkdir -p cache/send-guesses/spark_ds41
git archive "$source:packages/spark_ds41/spark_ds41" | tar -x -C cache/send-guesses/spark_ds41 || exit 1
for change in "${parts[@]:1}"; do # a constant of the pool or of the reader, for screening
    constant=${change%%=*} value=${change#*=}
    sed -i -E "s/^( *)$constant = [^ #]+/\1$constant = $value/; s/^#define $constant .*/#define $constant $value/" cache/send-guesses/spark_ds41/expert_slots/{cache.py,_reader.c}
    grep -hE "^ *$constant = |^#define $constant " cache/send-guesses/spark_ds41/expert_slots/{cache.py,_reader.c} || { echo "no constant $constant"; exit 1; }
done
while docker ps --format '{{.Names}}' | grep -q .; do echo "waiting for: $(docker ps --format '{{.Names}}' | xargs)"; sleep 10; done
if docker container inspect spark-ds41f > /dev/null 2>&1; then docker logs --timestamps spark-ds41f > "$out/replaced-container.log" 2>&1; fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; hostname; echo "step $step, spark_ds41 of $source"; journalctl -u fstrim --since "-1 hour" -q --no-pager | tail -1; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/_reader.c expert_slots/cache.py; do
        docker exec spark-ds41f sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-16
        sha256sum cache/send-guesses/spark_ds41/$file | cut -c1-16
    done | xargs >> "$out/summary.txt"
    timeout 1700 python3 "$client" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "expert_pool_timing|init engine|startup complete|memory_breakdown|global_slots|Traceback|Error" "$out/engine.log" | cut -c1-600 | tail -14 >> "$out/summary.txt"
grep MemAvailable /proc/meminfo >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
