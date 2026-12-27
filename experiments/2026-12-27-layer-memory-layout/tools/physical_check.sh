#!/bin/bash
# Where the weights of a running engine lie physically, one boot per arm, prepared as in ab_driver.sh. No timing.
#   physical_check.sh <output directory> <other nodes, comma separated> <arm>...
set -uo pipefail
out=$1 others=${2//,/ }; shift 2
tools=experiments/2026-12-27-page-kind-sort/tools here=experiments/2026-12-27-layer-memory-layout
everywhere() { local script; script=$(cat); for n in "" $others; do ${n:+ssh -o BatchMode=yes "$n"} sudo -n "$@" <<< "$script" 2>&1 | sed "s/^/  ${n:-head}: /" & done; wait; }
for arm in "$@"; do
  profile=$here/tp3-today.json; [ "$arm" = layers ] && profile=$here/tp3-layers.json
  run=$out/$arm; mkdir -p "$run"; echo "$(date -u +%H:%M:%S) == $arm"
  bin/spark --cluster-config "$profile" cluster stop --apply > "$run/stop.txt" 2>&1; sleep 5
  { everywhere python3 - --order mixed < $tools/sort_free_memory.py
    python3 $tools/todays_cleanup.py | everywhere sh
    [ "$arm" != today ] && everywhere python3 - < spark_ds41f/free_memory.py; } > "$run/memory.txt"
  bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape --empty-kv-cache > "$run/start.txt" 2>&1 || { echo "start failed"; tail -5 "$run/start.txt"; exit 1; }
  for n in "" $others; do
    ${n:+ssh -o BatchMode=yes "$n"} bash -s > "$run/samples-${n:-head}.txt" 2>&1 <<'NODE' &
work=$(mktemp -d); cd ~/projects/spark-ds41f && gcc -O2 -pthread -o "$work/find" experiments/2026-12-27-layer-memory-layout/tools/find_samples.c
docker cp -q spark-ds41f:/tmp/pool-samples.bin "$work/" && docker cp -q spark-ds41f:/tmp/pool-samples.json "$work/"
cat "$work/pool-samples.json"; echo; sudo -n "$work/find" "$work/pool-samples.bin"; rm -r "$work"
NODE
  done; wait
  wc -l "$run"/samples-*.txt | head -3
done
echo "$(date -u +%H:%M:%S) done"
