#!/usr/bin/env bash
# turn.sh OUTDIR HOLDER [NAME=COMMIT ...]: one turn on a node with 64 KiB pages: telling the halves, checked against physical
# addresses, the the unit tests, then the boots, by default without, with, with, without. HOLDER is the exact `holder` of
# ~/spark-hold.json under which this turn may run; nothing starts without it, nor while a container runs. Stops at the first
# thing that is wrong. With QUICK=1 it goes to the boots at once: about 11 minutes each.
set -uo pipefail
out=$(realpath -m "$1") holder=$2 H=~/spark-hold.json; shift 2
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
(( $# )) || set -- base-1=df4128d1feb55ddf71567550b8c58b1b2a3bd20f change-1=HEAD change-2=HEAD base-2=df4128d1feb55ddf71567550b8c58b1b2a3bd20f
$here/setup.sh "${@#*=}" || stop "setup"
if [[ -z ${QUICK:-} ]]; then
    SORT_ONLY=1 $here/halves.sh "$out/halves.txt" 96 64 || stop "the memory probe"
    awk '/ 8 sweeps:/{found = 1; sub("%", "", $3); if ($3 < 99) bad = 1} END {exit !found || bad}' "$out/halves.txt" || stop "timing does not tell the halves here"
    ours || stop "the hold has changed"
    $here/unit.sh "$out/unit.txt" || stop "unit tests"
fi
for a in "$@"; do
    ours || stop "the hold has changed"
    $here/arm.sh "${a%%=*}" "${a#*=}" straight,four,mid,long "$out" < /dev/null || stop "$a"
done
python3 $here/compare.py "$out" "${@%%=*}" | tee "$out/compare.txt"
echo "TURN DONE"
