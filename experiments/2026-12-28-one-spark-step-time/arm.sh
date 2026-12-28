#!/usr/bin/env bash
# One boot on this node: arm.sh NAME mixed|halves GROUPS OUTDIR
# Shuffles free memory, runs the clean-up of cluster start, sorts it by half (halves) or not (mixed), starts, runs client.py, stops.
set -uo pipefail
name=$1 order=$2 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-one-spark-step-time tools=experiments/2026-12-27-page-kind-sort/tools
profile=$here/base.json
mkdir -p "$out" cache/step-time-kv
sudo -n rm -f cache/step-time-kv/kv_slots.bin  # no conversations kept from the boot before
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ sudo -n python3 $tools/sort_free_memory.py --order mixed
  t0=$(date +%s.%N)
  python3 $tools/todays_cleanup.py | sudo -n sh
  t1=$(date +%s.%N)
  [[ $order == halves ]] && sudo -n python3 - < spark_ds41f/free_memory.py
  echo "clean-up $(echo "$t1 - $t0" | bc) s, sort $(echo "$(date +%s.%N) - $t1" | bc) s"
  grep Normal /proc/buddyinfo; } > "$out/memory.txt" 2>&1
t0=$(date +%s.%N)
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape 2>&1 |
    while IFS= read -r line; do echo "$(date +%s.%N | cut -c1-14) $line"; done > "$out/start.txt"
code=${PIPESTATUS[0]}
echo "start exit $code after $(echo "$(date +%s.%N) - $t0" | bc) s; $(grep clean-up "$out/memory.txt")" | tee "$out/summary.txt"
if [[ $code == 0 ]]; then
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader >> "$out/summary.txt"
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "startup complete|memory_breakdown|expert_pool_timing|without memory|ERROR|Traceback" "$out/engine.log" | cut -c1-420 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
