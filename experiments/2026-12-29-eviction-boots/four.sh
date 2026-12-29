#!/usr/bin/env bash
# four.sh OUTDIR HOLDER COMMIT END: the draft price without the hold. The unit test that failed with the hold, on the packages of `without`
# and `with`; the proof of both arms' code; four boots; the comparison. eight.sh with fewer arms: start-eight.sh copies it out of the
# checkout and starts it when it is called with RUN=four.sh. HOLDER is the exact `holder` of ~/spark-hold.json under which this may run.
# Stops at the first test, proof or boot that fails.
set -uo pipefail
out=$1 holder=$2 commit=$3 end=$4
# The engine of each arm: acfd7e80c68 and a2da0e417b6, each with 16c1ccecd16 (an expert that was just read is not overwritten by a late move)
without=03bfb28891e with=b0af621d580
checks=1ffb8e50a8ee881273cedb28b9cc40b099ae166f  # the check of a start
test=test_pool_prefill_current_chunk_recency_prevents_cross_layer_ping_pong
here=experiments/2026-12-29-eviction-boots first=experiments/2026-12-28-draft-price-boots tools=experiments/2026-12-28-pair-counts-by-row
boots=(${BOOTS:-without-1 with-1 with-2 without-2})  # BOOTS: what is left of them after a stop, in the same OUTDIR
cd ~/projects/draft-price || exit 1
ours() { [[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]]; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
move() { git checkout -q --detach "$1" || stop "the checkout of $1"; }
boot() {
    local arm=${1%-*}
    ours || stop "the hold has changed"
    CHECK=$out/check CLIENT=$first/client.py $first/arm.sh "$1" "${!arm}" "$out" < /dev/null
}
ours || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
[[ -z $(docker ps -aq --filter name='^spark-ds41f-draft-price$') ]] || stop "a container spark-ds41f-draft-price is left from before"
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || stop "the image spark-ds41f:exp-candidate-91-r12 is not on this node"
(( $(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l) >= 2 )) || stop "one Spark's Engram rows are missing"
(( $(df --output=avail -BG . | tail -1 | tr -dc 0-9) > 56 )) || stop "less than 56 GiB of the disk are free"
trap 'sudo -n rm -rf cache/draft-price cache/draft-price-kv' EXIT

move "$commit"; $tools/setup.sh $without $with || stop "setup"
git cat-file -e "$checks^{commit}" 2>/dev/null || git fetch -q --depth 1 origin "$checks" || stop "the check of a start"
mkdir -p "$out/check" && git archive "$checks" spark_ds41f scripts config | tar -x -C "$out/check" || stop "the check of a start"
python3 $here/prove.py "$out/check" without=$first/without.json=$without with=$first/with.json=$with 2>&1 | tee "$out/proof.txt" || stop "an arm does not run the commit it is named after, see $out/proof.txt"
mkdir -p "$out/tests"
for arm in without with; do
    grep -qs "^2 passed" "$out/tests/$arm.txt" && continue
    move "${!arm}"; mkdir "$out/tests/$arm"
    docker run --rm --name "draft-price-test-$arm" --gpus all --ipc host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 --memory=28g --network none \
        -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e TILELANG_CACHE_DIR=/c/tilelang -v "$PWD/scripts/release_tests:/b:ro" -v "$out/tests/$arm:/c" \
        -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" \
        -w /opt/spark-ds41f/candidate/spark_ds41 --entrypoint python3 spark-ds41f:exp-candidate-91-r12 \
        -m pytest -q -rfE -p no:cacheprovider -p tblib_stub --basetemp=/c/tmp tests/kernels/moe/test_deepseek_v41_expert_slots.py -k $test < /dev/null > "$out/tests/$arm.txt" 2>&1 \
        && grep -q "^2 passed" "$out/tests/$arm.txt" || stop "$test fails on $arm too, see $out/tests/$arm.txt: no boots"
    echo "$(date -u +%T) $arm: $(tail -1 "$out/tests/$arm.txt")"
done
move "$commit"

for name in "${boots[@]}"; do boot "$name" || stop "$name"; done
of() { (cd "$out" && for f in $1-*/client.txt; do [[ $(tail -1 "$f") == ok ]] && dirname "$f"; done) | sort; }
python3 $tools/compare.py "$out" $(of without) $(of with) | tee "$out/compare.txt"
python3 $first/check.py "$out" $(of without) $(of with) | tee "$out/check.txt"
echo "TURN DONE $(date -u +%T)"
