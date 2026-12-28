#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT GROUPS OUTDIR
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine.
set -uo pipefail
name=$1 version=$2 groups=$3; out=$(realpath -m "$4")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-slots-in-the-fast-half profile=$here/engine.json
own=spark-ds41f-fast-half  # container.name of the profile: a service's stopped container on the node stays as it is
rm -rf cache/fast-half/engine && mkdir -p "$out" cache/fast-half/engine cache/fast-half-kv
sudo -n rm -f cache/fast-half-kv/kv_slots.bin
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/fast-half/engine || exit 1
if [[ $name == look-* ]]; then  # look.py: which half everything lies in
    sudo -n rm -f cache/fast-half-kv/look cache/fast-half-kv/look.json; to=cache/fast-half/engine
    cp $here/look.py $to/look.py; cp packages/spark_ds41/spark_ds41/expert_slots/halves.py $to/look_halves.py
    sed -i 's/^\( *\)self.slot_ready_np\[self.mapped_slots :\] = 0  # never a victim$/&\n\1from spark_ds41 import look; look.start(self)/' $to/expert_slots/cache.py
    grep -q look.start $to/expert_slots/cache.py || exit 1
fi
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node: nothing started"; exit 1; }
room=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)  # the engine reserves 16 GiB for conversations, and its first start on a node writes 196 GiB of Engram rows
(( room > 80 + ($(ls ../spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l) < 2 ? 196 : 0) )) || { echo "only $room GiB free on the disk: nothing started"; exit 1; }
for i in {1..300}; do (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) && break; sleep 2; done
(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )) || { echo "less than 110 GiB available: nothing started"; exit 1; }
{ date -u +%FT%TZ; hostname; git rev-parse HEAD "$version"; } > "$out/summary.txt"
drive() { sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -iE "^temperature|Thermal Management" | tr -s ' \t' ' ' | tr '\n' ';'; echo; }  # it slows down when hot
drive >> "$out/summary.txt"
# The profile's own guard looks every 0.25 s while the engine starts and every 2 s afterwards; this one every 10 ms.
sudo -n python3 $here/guard.py --container $own 2.5 40 > "$out/guard.txt" 2>&1 &
guard=$!
bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    if [[ $groups == nothing ]]; then echo ok > "$out/client.txt"
    else python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"; fi
    if [[ $name == look-* ]]; then
        sleep 5; touch cache/fast-half-kv/look; for i in {1..120}; do [[ -e cache/fast-half-kv/look.json ]] && break; sleep 1; done; cp cache/fast-half-kv/look.json "$out/"
    fi
    nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader >> "$out/summary.txt"
fi
docker logs --timestamps $own > "$out/engine.log" 2>&1
grep -E "Sorted |no two halves|init engine|startup complete|memory_breakdown|global_slots|stay without memory|KV cache size" "$out/engine.log" | cut -c1-420 | tail -30 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
docker rm $own >> "$out/stop.txt" 2>&1
drive >> "$out/summary.txt"
sleep 1; left=$(pgrep -P $guard) && sudo -n kill $left  # it still waits if the engine did not start
cat "$out/guard.txt" >> "$out/summary.txt"
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
[[ $code == 0 && $(tail -1 "$out/client.txt" 2>/dev/null) == ok ]]
