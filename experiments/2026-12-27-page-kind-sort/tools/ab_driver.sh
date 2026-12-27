#!/bin/bash
# Engine boots that differ only in the order of free memory. Runs on the head node, in its deployment checkout.
#   BENCH="<bench arguments>" ab_driver.sh <profile> <output directory> <other nodes, comma separated> <arm>...
# Every boot starts from the same scrambled memory, then: "today" runs the cleanup cluster start had before,
# "halves" runs that cleanup and free_memory.py after it.
set -uo pipefail
profile=$1 out=$2 others=${3//,/ }; shift 3
tools=experiments/2026-12-27-page-kind-sort/tools
mkdir -p "$out"
# HEARTBEAT=0 where another session keeps the hold file.
( [ "${HEARTBEAT:-1}" = 1 ] || exit 0; while sleep 60; do for n in "" $others; do ${n:+ssh -o BatchMode=yes "$n"} bash -c 'now=$(date -u +%Y-%m-%dT%H:%M:%SZ); [ -e ~/spark-hold.json ] && sed -i "s/\"heartbeat\": \"[^\"]*\"/\"heartbeat\": \"$now\"/" ~/spark-hold.json' 2>/dev/null; done; done ) & beat=$!
trap 'kill $beat 2>/dev/null' EXIT
everywhere() { # the script on stdin, as root, on every node at once
  local script; script=$(cat); for n in "" $others; do ${n:+ssh -o BatchMode=yes "$n"} sudo -n "$@" <<< "$script" 2>&1 | sed "s/^/  ${n:-head}: /" & done; wait $(jobs -p | grep -v "^$beat\$")
}
number=0
for arm in "$@"; do
  number=$((number + 1)); run=$out/$number-$arm; mkdir -p "$run"
  echo "$(date -u +%H:%M:%S) == $number $arm"
  bin/spark --cluster-config "$profile" cluster stop --apply > "$run/stop.txt" 2>&1; sleep 15
  { everywhere python3 - --order mixed < $tools/sort_free_memory.py
    python3 $tools/todays_cleanup.py | everywhere sh
    [ "$arm" = halves ] && everywhere python3 - < spark_ds41f/free_memory.py
    grep Normal /proc/buddyinfo; } | tee "$run/memory.txt"
  bin/spark --cluster-config "$profile" cluster start --apply --replace ${START-"--change-shape"} --unqualified-shape --empty-kv-cache > "$run/start.txt" 2>&1 || { echo "start failed"; tail -5 "$run/start.txt"; continue; }
  docker logs spark-ds41f > "$run/engine.txt" 2>&1
  echo "$(date -u +%H:%M:%S) serving"
  bin/spark --cluster-config "$profile" bench $BENCH --cool-below 57 --cool-timeout 300 --allow-mismatch --label "$number-$arm" --output "$run/bench" > "$run/bench.txt" 2>&1; echo "bench exit $?"
  tail -25 "$run/bench.txt"
done
echo "$(date -u +%H:%M:%S) done"
