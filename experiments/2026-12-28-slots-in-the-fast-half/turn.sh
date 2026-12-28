#!/usr/bin/env bash
# turn.sh OUTDIR HOLDER: one turn on a node with 64 KiB pages: telling the halves, checked against physical addresses, the
# unit tests, then the four boots. HOLDER is the exact `holder` of ~/spark-hold.json under which this turn may run; nothing
# starts without it, nor while a container runs. Stops at the first thing that is wrong.
set -uo pipefail
out=$(realpath -m "$1") holder=$2 H=~/spark-hold.json
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-slots-in-the-fast-half; mkdir -p "$out"
ours() { [[ $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["holder"])' $H 2>/dev/null) == "$holder" ]]; }
stop() { echo "STOP: $*"; exit 1; }
ours || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
if [[ $holder == slots-in-the-fast-half* ]]; then  # somebody else's hold has its own heartbeat
    ( while ours; do sed -i "s/\"heartbeat\": \"[^\"]*\"/\"heartbeat\": \"$(date -u +%FT%TZ)\"/" $H; sleep 60; done ) & heart=$!
    trap 'kill $heart 2>/dev/null' EXIT
fi
$here/setup.sh || stop "setup"
SORT_ONLY=1 $here/halves.sh "$out/halves.txt" 96 64 || stop "the memory probe"
awk '/ 8 sweeps:/{found = 1; sub("%", "", $3); if ($3 < 99) bad = 1} END {exit !found || bad}' "$out/halves.txt" || stop "timing does not tell the halves here"
ours || stop "the hold has changed"
$here/unit.sh "$out/unit.txt" || stop "unit tests"
for a in "base-1 df4128d1feb" "change-1 HEAD" "change-2 HEAD" "base-2 df4128d1feb"; do
    ours || stop "the hold has changed"
    $here/arm.sh $a straight,four,mid,long "$out" < /dev/null || stop "$a"
    [[ $a != change-1* ]] || grep -q "Sorted " "$out/change-1/engine.log" || stop "the memory was not sorted"
done
python3 $here/compare.py "$out" base-1 base-2 change-1 change-2 | tee "$out/compare.txt"
echo "TURN DONE"
