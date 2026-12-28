#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT GROUPS OUTDIR
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 commit=$2 groups=$3; out=$(realpath -m "$4")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-pair-counts-by-row profile=$here/engine.json own=spark-ds41f-pair-counts
rm -rf cache/pair-counts/engine && mkdir -p "$out" cache/pair-counts/engine cache/pair-counts-kv
sudo -n rm -f cache/pair-counts-kv/kv_slots.bin
git archive "$commit:packages/spark_ds41/spark_ds41" | tar -x -C cache/pair-counts/engine || exit 1
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node: nothing started"; exit 1; }
(( $(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l) >= 2 )) || { echo "no Engram rows for one Spark here: a start would write 196 GiB"; exit 1; }
room=$(df --output=avail -BG . | tail -1 | tr -dc 0-9); [[ -e cache/pair-counts-kv/kv_ring_r0.bin ]] || room=$((room - 16))
(( room > 40 )) || { echo "the start would leave $room GiB of the disk: nothing started"; exit 1; }
for i in {1..300}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) || { echo "less than 110 GiB available: nothing started"; exit 1; }
drive() { sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "^temperature|Thermal Management" | tr -s ' \t' ' ' | tr '\n' ';'; echo; }  # it slows down when hot
{ date -u +%FT%TZ; hostname; echo "scripts $(git rev-parse HEAD), engine $commit"; drive; } > "$out/summary.txt"
python3 $here/drive.py "$(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/engram-layer14-tp1-rank0-*.packed | head -1)" | tee -a "$out/summary.txt"
sudo -n python3 $here/guard.py --container $own 2.5 40 > "$out/guard.txt" 2>&1 &
guard=$!
bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in cache.py _reader.c; do
        [[ $(docker exec $own sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/expert_slots/$file | cut -c1-16) == $(git show "$commit:packages/spark_ds41/spark_ds41/expert_slots/$file" | sha256sum | cut -c1-16) ]] || { echo "the engine does not run $commit's $file" | tee -a "$out/summary.txt"; code=1; }
    done
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
    nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader >> "$out/summary.txt"
fi
docker logs --timestamps $own > "$out/engine.log" 2>&1
grep -E "init engine|startup complete|memory_breakdown|global_slots|KV cache size|Traceback|ERROR" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker rm $own >> "$out/stop.txt" 2>&1
drive >> "$out/summary.txt"
sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left  # it still waits if the engine did not start
cat "$out/guard.txt" >> "$out/summary.txt"
echo "arm $name done $(date -u +%T), client $(tail -1 "$out/client.txt" 2>/dev/null)"
[[ $code == 0 && $(tail -1 "$out/client.txt" 2>/dev/null) == ok ]]
