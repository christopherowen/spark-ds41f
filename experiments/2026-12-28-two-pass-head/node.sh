#!/usr/bin/env bash
# Everything this change still needs, on one node: node.sh tests|boots|all|more|arms NAME:COMMIT...|checked NAME:COMMIT...
#   tests  unit tests, then the kernels on the captured inputs in ~/two-pass-head/inputs; no engine; about 20 minutes
#   boots  four boots of the one-Spark engine, without and with the change in turn; about 80 minutes
#   all    boots after the tests, only if none failed
#   more   unit tests, then the kernels with the best four certified only within 0.75 of the best, with the shipped directions and with
#          directions fitted on other text, and steps joined to 24, 48 and 100 rows; about 12 minutes
#   arms   more boots of any commits, about 9 minutes each. Uses the engine file the other boots left, and leaves it
#   checked  unit tests and the kernels as they are chosen in the engine, about 5 minutes, then arms, only if none failed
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
more() {
    run unit-halves-2 -m pytest -q $tests/test_deepseek_v41_tilelang_head_halves.py -p no:cacheprovider || exit 1
    for way in never always; do
        run gap-$way bench.py /t/here/gap-$way.json --one-pass $way --gap 0.75 --parts --check || exit 1
    done
    run fit directions.py /t/here/fit-held-out.json --save || exit 1
    for kind in code prose other; do
        run held-$kind bench.py /t/here/held-$kind.json --directions $kind --one-pass never
        run held-$kind-gap bench.py /t/here/held-$kind-gap.json --directions $kind --one-pass never --gap 0.75
        for rows in 24 48; do run held-$kind-gap-join$rows bench.py /t/here/held-$kind-gap-join$rows.json --directions $kind --one-pass never --join $rows --gap 0.75; done
    done
    run join100-served bench.py /t/here/join100-served.json --join 100 --check
}
arms() {  # arms NAME:COMMIT...: more boots, one request and four at a time only (the first 20 groups of the others), with every step's borders marked
    local arm
    for arm in "$@"; do
        ours || { echo "the hold has changed hands; stopping before ${arm%%:*}"; exit 1; }
        (( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB free; stopping before ${arm%%:*}"; exit 1; }
        $here/boot.sh ${arm%%:*} ${arm##*:} boot straight,four $out
    done
}
one() {  # one NAME:COMMIT...: the tests of asking for one candidate a row, then boots that end with 64 replies whose rows collapse
    local arm w=/t/tests/v1/worker
    run unit-one -m pytest -q $w/test_gpu_sink.py $w/test_gpu_shard_grammar.py $w/test_gpu_sampler_extensions.py $w/test_dead_rows.py $w/gpu/test_greedy_verification.py /t/tests/test_lite.py -p no:cacheprovider
    run one-of-four bench.py /t/here/one-of-four.json --gap 0.75 --check || exit 1
    for arm in "$@"; do
        ours || { echo "the hold has changed hands; stopping before ${arm%%:*}"; exit 1; }
        (( $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) >= 40 )) || { echo "less than 40 GiB free; stopping before ${arm%%:*}"; exit 1; }
        $here/boot.sh ${arm%%:*} ${arm##*:} boot straight,four,sunk $out
    done
}
checked() {
    run unit-halves-3 -m pytest -q $tests/test_deepseek_v41_tilelang_head_halves.py -p no:cacheprovider || exit 1
    run gap-served bench.py /t/here/gap-served.json --gap 0.75 --check || exit 1
    arms "$@"
}
case ${1:-} in
tests) tests ;;
boots) boots ;;
all) tests && boots ;;
more) more ;;
arms) shift; arms "$@" ;;
checked) shift; checked "$@" ;;
one) shift; one "$@" ;;
*) sed -n 2,13p "$0"; exit 2 ;;
esac
