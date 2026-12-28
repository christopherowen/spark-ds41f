#!/usr/bin/env bash
# Everything this change still needs, on one node: node.sh tests|boots
#   tests  unit tests, then the kernels on the captured inputs in ~/two-pass-head/inputs; no engine; about 20 minutes
#   boots  four boots of the one-Spark engine, without and with the change in turn; about 80 minutes
# Runs only while ~/spark-hold.json names two-pass-head, keeps its heartbeat, and stops at the first failed test. Results: ~/two-pass-head/out.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-two-pass-head out=~/two-pass-head/out base=3110838d417eda62f04c5a92cdba4a6d224b832d change=$(git rev-parse HEAD)
export IMAGE=spark-ds41f:exp-candidate-91-r10
hold=~/spark-hold.json
[[ $(jq -r .holder $hold 2> /dev/null) == two-pass-head* ]] || { echo "the hold of this node does not name two-pass-head"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "containers are running here:"; docker ps --format "{{.Names}} {{.Status}}"; exit 1; }
mkdir -p $out
( while [[ $(jq -r .holder $hold) == two-pass-head* ]]; do
    jq --arg t "$(date -u +%FT%TZ)" '.heartbeat = $t' $hold > ~/.two-pass-hold.new && mv ~/.two-pass-hold.new $hold; sleep 50; done ) & beat=$!
trap 'kill $beat 2> /dev/null' EXIT
tests=/t/tests/kernels/quantization
run() { name=$1; shift; TAIL=3 $here/run.sh $out/$name.txt "$@"; code=$?; mv $here/*-*.json $out/ 2> /dev/null; echo "$(date -u +%T) $name exit $code"; return $code; }
case ${1:-} in
tests)
    run unit-halves -m pytest -q $tests/test_deepseek_v41_tilelang_head_halves.py -p no:cacheprovider || exit 1
    run unit-drafter -m pytest -q $tests/test_deepseek_v41_tilelang_vocab.py -k drafter -p no:cacheprovider || exit 1
    run bench-served bench.py /t/here/bench-served.json --parts --check || exit 1
    run bench-one-pass bench.py /t/here/bench-one-pass.json --one-pass always --parts --check || exit 1
    for rows in 24 48 100; do for way in never always; do
        run join$rows-$way bench.py /t/here/join$rows-$way.json --one-pass $way --join $rows --parts
    done; done
    run bench-drafter bench_drafter.py /t/here/bench-drafter.json
    run sweep-both sweep.py /t/here/sweep-both.json both second --rows 9-16 ;;
boots)
    (( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) > 160 )) || { echo "the conversation store needs up to 128 GB; less than 160 GB are free"; exit 1; }
    git fetch -q --depth 1 origin $base
    for arm in base-1:$base change-1:$change base-2:$base change-2:$change; do
        $here/boot.sh ${arm%%:*} ${arm##*:} boot straight,four,kinds,sampled $out
    done
    python3 $here/compare.py $out base-1 change-1 base-2 change-2 | tee $out/compare.txt ;;
*) sed -n 2,6p "$0"; exit 2 ;;
esac
