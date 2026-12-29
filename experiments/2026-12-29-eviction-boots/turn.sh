#!/usr/bin/env bash
# turn.sh OUTDIR HOLDER [NAME-NUMBER...]: the unit tests of this checkout's package, then the boots, by default held-1 whole-1 whole-2 held-2, and
# the comparison. HOLDER is the exact `holder` of ~/spark-hold.json under which this may run. About 21 minutes a boot, 90 in all.
# The checkout is ~/projects/draft-price, as the profiles name it. It needs one Spark's Engram rows on the node.
set -uo pipefail
held=4de50690145 whole=de4215bc6aa  # the stack with the fixed price and the hold; the same with all eviction rules of this branch
out=$(realpath -m "$1") holder=$2; shift 2; (( $# )) || set -- held-1 whole-1 whole-2 held-2
cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-29-eviction-boots arms=experiments/2026-12-28-draft-price-boots tools=experiments/2026-12-28-pair-counts-by-row
ours() { [[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]]; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
ours || stop "the hold does not name $holder"
[[ $PWD == "$(realpath ~)/projects/draft-price" ]] || stop "the profiles name ~/projects/draft-price, this is $PWD"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
[[ -z $(docker ps -aq --filter name='^spark-ds41f-draft-price$') ]] || stop "a container spark-ds41f-draft-price is left from before"
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || stop "the image spark-ds41f:exp-candidate-91-r12 is not on this node"
(( $(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l) >= 2 )) || stop "one Spark's Engram rows are missing"
(( $(df --output=avail -BG . | tail -1 | tr -dc 0-9) > 56 )) || stop "less than 56 GiB of the disk are free"
mkdir -p "$out"; $tools/setup.sh $held $whole || stop "setup"
[[ $(git rev-parse HEAD:packages/spark_ds41) == $(git rev-parse "$whole:packages/spark_ds41") ]] || stop "this checkout does not have the package of $whole"
trap 'sudo -n rm -rf cache/draft-price cache/draft-price-kv' EXIT
$tools/tests.sh "$out/tests" < /dev/null || stop "a unit test failed, see $out/tests: no boots"
for name in "$@"; do
    arm=${name%-*}; [[ $arm == held || $arm == whole ]] || stop "no arm $arm"
    ours || stop "the hold has changed"
    CLIENT=$here/client.py $arms/arm.sh "$name" "${!arm}" "$out" < /dev/null || stop "$name"
done
python3 $tools/compare.py "$out" $(printf "%s\n" "$@" | sort) | tee "$out/compare.txt"  # held first: the reference
python3 $here/beside.py "$out" $(printf "%s\n" "$@" | sort) | tee "$out/beside.txt"
echo "TURN DONE $(date -u +%T)"
