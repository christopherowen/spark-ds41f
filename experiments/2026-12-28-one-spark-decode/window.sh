#!/usr/bin/env bash
# window.sh OUTDIR NEXT "NAME STEP"...   Waits until this node's hold names this experiment, keeps the hold fresh, runs the unit
# tests of the steps `first` and `keep`, then the boots, and hands the node to NEXT. A step whose tests fail is not booted. If a boot does not start, everything stops and the node is kept.
set -uo pipefail
R=$1 next=$2; shift 2
H=~/spark-hold.json; ME="one-spark-decode (exp/2026-12-28-one-spark-decode)"; since=
mine() { grep -qF "\"holder\": \"$ME\"" $H 2>/dev/null; }
write() { printf '{\n "holder": "%s",\n "since": "%s",\n "expected_end": null,\n "heartbeat": "%s",\n "nodes": ["%s"],\n "rule": "timing one engine on this node: no other work here; ask in ~/spark-request.json"\n}\n' "$1" "$since" "$(date -u +%FT%TZ)" "$(hostname)" > $H.new && mv $H.new $H; }
until mine; do sleep 5; done
since=$(date -u +%FT%TZ)
( while mine; do write "$ME"; sleep 45; done ) & heart=$!
mkdir -p "$R"; cd "$(git rev-parse --show-toplevel)"; echo "$since holder on $(hostname), $(git rev-parse --short=11 HEAD)"
failed=" "
for step in first keep; do
    [[ $(tail -n 1 "$R/unit-$step.txt" 2>/dev/null) == "exit 0" ]] && { echo "the tests of $step passed in an earlier try"; continue; }
    bash experiments/2026-12-28-one-spark-decode/unit.sh $step "$R/unit-$step.txt" || failed+="$step "
done
echo "tests done $(date -u +%T), failed:$failed"
for arm in "$@"; do
    read -r name step <<< "$arm"
    [[ $failed == *" $step "* ]] && { echo "$name not booted: the tests of $step failed"; continue; }
    mine || { echo "the node names somebody else"; break; }
    bash experiments/2026-12-28-one-spark-decode/arm.sh "$name" "$step" straight,four,mid,long "$R" ||
        { kill $heart; echo "STOPPED: $name did not start; the hold stays. $(tail -n 3 "$R/$name/start.txt" | cut -c1-300)"; exit 1; }
done
kill $heart; mine && write "$next"; echo "WINDOW DONE $(date -u +%FT%TZ)"
