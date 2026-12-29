#!/usr/bin/env bash
# turn.sh OUTDIR HOLDER TESTED "NAME COMMIT"...: the unit tests of the commit TESTED, which must be checked out, then the boots in the order given.
# HOLDER is the exact `holder` of ~/spark-hold.json under which this may run; nothing starts without it, nor while a container
# runs. The hold's heartbeat is somebody else's. Stops at the first thing that is wrong.
set -uo pipefail
out=$(realpath -m "$1") holder=$2 tested=$3; shift 3
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-pair-counts-by-row; mkdir -p "$out"
ours() { [[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]]; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
ours || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
$here/setup.sh $(printf '%s\n' "$@" | awk '{print $2}' | sort -u) || stop "setup"
if [[ $tested != none ]]; then
    git diff --quiet "$tested" HEAD -- packages && [[ -z $(git status --porcelain packages) ]] || stop "the checkout has other packages than $tested"
    $here/tests.sh "$out/tests" || stop "unit tests"
fi
for a in "$@"; do
    ours || stop "the hold has changed"
    $here/arm.sh $a straight,four,mid,long,copy "$out" < /dev/null || stop "$a"
done
echo "TURN DONE $(date -u +%T)"
