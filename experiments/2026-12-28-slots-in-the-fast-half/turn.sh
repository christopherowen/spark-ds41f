#!/usr/bin/env bash
# turn.sh OUTDIR: one turn on a node whose hold names this experiment: unit tests, then the four boots, with the hold's
# heartbeat. The first boot with the change is looked at before the others run: it has to start and to sort its memory.
set -uo pipefail
out=$(realpath -m "$1"); H=~/spark-hold.json; me="slots-in-the-fast-half ("
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-slots-in-the-fast-half; mkdir -p "$out"
mine() { grep -qF "\"holder\": \"$me" $H 2>/dev/null; }
mine || { echo "the node is not held for this experiment"; exit 1; }
( while mine; do sed -i "s/\"heartbeat\": \"[^\"]*\"/\"heartbeat\": \"$(date -u +%FT%TZ)\"/" $H; sleep 60; done ) & heart=$!
trap 'kill $heart 2>/dev/null' EXIT
$here/setup.sh || exit 1
$here/unit.sh "$out/unit.txt" || { echo "STOP: unit tests"; exit 1; }
for a in "base-1 3110838d417" "change-1 HEAD" "change-2 HEAD" "base-2 3110838d417"; do
    mine || { echo "STOP: the node names somebody else"; exit 1; }
    $here/arm.sh $a straight,four,mid,long "$out" < /dev/null || { echo "STOP: $a"; exit 1; }
    [[ $a != change-1* ]] || grep -q "Sorted " "$out/change-1/engine.log" || { echo "STOP: the memory was not sorted"; exit 1; }
done
python3 $here/compare.py "$out" base-1 base-2 change-1 change-2 | tee "$out/compare.txt"
echo "TURN DONE"
