#!/usr/bin/env bash
# Everything this change still needs, on one node: node.sh tests|boots|all|wide
#   tests  unit tests, then the kernels on the captured inputs in ~/two-pass-head/inputs; no engine; about 20 minutes
#   boots  four boots of the one-Spark engine, without and with the change in turn; about 80 minutes
#   all    boots after the tests, only if none failed
#   wide   unit tests again, then steps joined to 48 rows with directions fitted on other text, and to 100 rows as served; about 10 minutes
# Runs only while the holder in ~/spark-hold.json is "one-spark work: two-pass-head" (or "... output head"), keeps its heartbeat while it
# runs, and stops at the first failed test. It never stops an engine it did not start. Results: ~/two-pass-head/out.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-two-pass-head out=~/two-pass-head/out base=3110838d417eda62f04c5a92cdba4a6d224b832d change=$(git rev-parse HEAD)
export IMAGE=spark-ds41f:exp-candidate-91-r10
hold=~/spark-hold.json
ours() { [[ $(jq -r .holder $hold 2> /dev/null) =~ ^one-spark\ work:\ (two-pass-head|output[\ -]head)$ ]]; }
ours || { echo "the hold of this node does not name two-pass-head"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "containers are running here:"; docker ps --format "{{.Names}} {{.Status}}"; exit 1; }
mkdir -p $out
( while ours; do
    jq --arg t "$(date -u +%FT%TZ)" '.heartbeat = $t' $hold > ~/.two-pass-hold.new && mv ~/.two-pass-hold.new $hold; sleep 50; done ) & beat=$!
trap 'kill $beat 2> /dev/null' EXIT
tests=/t/tests/kernels/quantization
run() { name=$1; shift; TAIL=3 $here/run.sh $out/$name.txt "$@"; code=$?; mv $here/*-*.json $out/ 2> /dev/null; echo "$(date -u +%T) $name exit $code"; return $code; }
tests() {
    # Without captures the comparison would cover no step and pass.
    (( $(ls ~/two-pass-head/inputs/steps-*.pt 2> /dev/null | wc -l) == 32 )) || { echo "~/two-pass-head/inputs does not hold the 32 captures"; exit 1; }
    # The one-pass kernel adds the halves before it multiplies; this version is new. Its time decides nothing here.
    run one-pass-9-16 bench.py /t/here/one-pass-9-16.json --rows 9-16 --one-pass always --parts --check
    run unit-halves -m pytest -q $tests/test_deepseek_v41_tilelang_head_halves.py -p no:cacheprovider || exit 1
    run unit-drafter -m pytest -q $tests/test_deepseek_v41_tilelang_vocab.py -k drafter -p no:cacheprovider || exit 1
    run bench-served bench.py /t/here/bench-served.json --parts --check || exit 1
    run bench-one-pass bench.py /t/here/bench-one-pass.json --one-pass always --parts --check || exit 1
    for rows in 24 48 100; do for way in never always; do
        run join$rows-$way bench.py /t/here/join$rows-$way.json --one-pass $way --join $rows --parts
    done; done
    run bench-drafter bench_drafter.py /t/here/bench-drafter.json
    run sweep-both sweep.py /t/here/sweep-both.json both second --rows 9-16
    return 0
}
boots() {
    trap 'kill $beat 2> /dev/null; sudo -n rm -f ~/two-pass-head/kv/kv_ring_r0.bin' EXIT  # the engine's 128 GiB of saved conversations
    git fetch -q --depth 1 origin $base
    for arm in base-1:$base change-1:$change base-2:$base change-2:$change; do
        ours || { echo "the hold has changed hands; stopping before ${arm%%:*}"; exit 1; }
        need=40; [[ -e ~/two-pass-head/kv/kv_ring_r0.bin ]] || need=168
        (( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= need )) || { echo "less than $need GiB free; stopping before ${arm%%:*}"; exit 1; }
        $here/boot.sh ${arm%%:*} ${arm##*:} boot straight,four,kinds,sampled $out
    done
    python3 $here/compare.py $out base-1 change-1 base-2 change-2 | tee $out/compare.txt
}
wide() {
    run unit-halves-2 -m pytest -q $tests/test_deepseek_v41_tilelang_head_halves.py -p no:cacheprovider || exit 1
    run fit directions.py /t/here/fit-held-out.json --save || exit 1
    for kind in code prose other; do for rows in 24 48; do
        run held-$kind-join$rows bench.py /t/here/held-$kind-join$rows.json --directions $kind --one-pass never --join $rows
    done; done
    run join100-served bench.py /t/here/join100-served.json --join 100 --check
}
case ${1:-} in
tests) tests ;;
boots) boots ;;
all) tests && boots ;;
wide) wide ;;
*) sed -n 2,9p "$0"; exit 2 ;;
esac
