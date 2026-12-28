#!/usr/bin/env bash
# turn.sh OUTDIR HOLDER [NAME-NUMBER...]: the boots, by default without-1 with-1 with-2 without-2, then compare.py and check.py.
# HOLDER is the exact `holder` of ~/spark-hold.json under which this may run; nothing starts without it, nor while a container
# runs. The hold's heartbeat is its holder's. Stops at the first thing that is wrong. About 17 minutes a boot.
# A node without the Engram rows of one Spark writes them first (196 GiB, about 10 minutes) in a start that is not timed.
set -uo pipefail
without=acfd7e80c68 with=a2da0e417b6  # the stack, and the stack with exp/2026-12-28-fix-draft-price merged
out=$(realpath -m "$1") holder=$2; shift 2; (( $# )) || set -- without-1 with-1 with-2 without-2
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-draft-price-boots tools=experiments/2026-12-28-pair-counts-by-row; mkdir -p "$out"
ours() { [[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]]; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
room() { df --output=avail -BG . | tail -1 | tr -dc 0-9; }
rows() { ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l; }
ours || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
[[ -z $(docker ps -aq --filter name='^spark-ds41f-draft-price$') ]] || stop "a container spark-ds41f-draft-price is left from before"
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || stop "the image spark-ds41f:exp-candidate-91-r12 is not on this node"
$tools/setup.sh $without $with || stop "setup"
trap 'sudo -n rm -rf cache/draft-price cache/draft-price-kv' EXIT
if (( $(rows) < 2 )); then
    (( $(room) > 260 )) || stop "one Spark's Engram rows are missing, and with them only $(( $(room) - 212 )) GiB would be left"
    echo "$(date -u +%T) one Spark's Engram rows are missing: a start that writes them"
    mkdir -p cache/draft-price/engine cache/draft-price-kv && git archive "$without:packages/spark_ds41/spark_ds41" | tar -x -C cache/draft-price/engine
    bin/spark --cluster-config $here/without.json cluster start --apply --change-shape --unqualified-shape > "$out/prepare.txt" 2>&1; code=$?
    bin/spark --cluster-config $here/without.json cluster stop --apply >> "$out/prepare.txt" 2>&1; docker rm spark-ds41f-draft-price >> "$out/prepare.txt" 2>&1
    (( code == 0 && $(rows) >= 2 )) || stop "the start that writes the Engram rows failed, see $out/prepare.txt"
    sleep 300  # the drive is slow after a large write
fi
(( $(room) > 56 )) || stop "only $(room) GiB of the disk are free"
for name in "$@"; do
    arm=${name%-*}; [[ $arm == with || $arm == without ]] || stop "no arm $arm"
    ours || stop "the hold has changed"
    $here/arm.sh "$name" "${!arm}" "$out" < /dev/null || stop "$name"
done
python3 $tools/compare.py "$out" "$@" | tee "$out/compare.txt"
python3 $here/check.py "$out" "$@" | tee "$out/check.txt"
echo "TURN DONE $(date -u +%T)"
