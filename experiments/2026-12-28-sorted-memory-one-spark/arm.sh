#!/usr/bin/env bash
# One boot on this node: arm.sh NAME without|with|normal OUTDIR
# Shuffles free memory and runs the clean-up of cluster start. "with" then sorts free memory, "without" does not.
# "normal" leaves clean-up and sort to cluster start. Then: start, client.py (not for "normal"), where the slots lie, stop.
set -uo pipefail
name=$1 order=$2 out=$3/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-sorted-memory-one-spark tools=experiments/2026-12-27-page-kind-sort/tools
profile=$here/base.json; [[ $order == normal ]] && profile=$here/normal.json
experts=${EXPERTS:?the directory of the prepared expert files on this node}
mkdir -p "$out" cache/sorted-memory-kv
sudo -n rm -f cache/sorted-memory-kv/kv_slots.bin  # no conversations kept from the boot before
gcc -O2 -pthread -o cache/where_experts "$here/where_experts.c" || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ sudo -n python3 $tools/sort_free_memory.py --order mixed
  if [[ $order != normal ]]; then
      t0=$(date +%s.%N)
      python3 $tools/todays_cleanup.py | sudo -n sh
      t1=$(date +%s.%N)
      [[ $order == with ]] && sudo -n python3 - < spark_ds41f/free_memory.py
      echo "clean-up $(echo "$t1 - $t0" | bc) s, sort $(echo "$(date +%s.%N) - $t1" | bc) s"
  fi
  grep Normal /proc/buddyinfo; } > "$out/memory.txt" 2>&1
t0=$(date +%s.%N)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape 2>&1 |
    while IFS= read -r line; do echo "$(date +%s.%N | cut -c1-14) $line"; done > "$out/start.txt"
code=${PIPESTATUS[0]}
echo "$order: start exit $code after $(echo "$(date +%s.%N) - $t0" | bc) s; $(grep clean-up "$out/memory.txt")" | tee "$out/summary.txt"
if [[ $code == 0 && $order != normal ]]; then
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" 2>&1 | tee "$out/client.txt"
fi
nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader >> "$out/summary.txt"
grep . /sys/kernel/mm/hugepages/*/nr_hugepages >> "$out/summary.txt"
if [[ $code == 0 ]]; then
    sudo -n cache/where_experts "$experts" > "$out/where.log" 2>> "$out/summary.txt"
    python3 "$here/where_table.py" "$out/where.log" | tee "$out/where.txt"
fi
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "startup complete|memory_breakdown|sponge|without memory|ERROR|Traceback" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
