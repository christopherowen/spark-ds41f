#!/usr/bin/env bash
# The repository's own tests on this branch's package, without the timing harness: branch_tests.sh OUTDIR
# Covers every test that names a kernel maker with the directive, the kernel start-up and cache tests, and the PDL checks. Four files at once,
# so nothing may be timed meanwhile. FILES="tests/... tests/..." runs those instead. A file that fails runs again with the base commit's package: does it fail there too?
set -uo pipefail
out=$(realpath -m "$1"); mkdir -p "$out" ~/mma-throughput/tilelang-tests; cd "$(git rev-parse --show-toplevel)"
image=${IMAGE:-$(jq -r .set.container.image experiments/2026-12-27-candidate-91/tp1.json)}
files=(tests/kernels/moe/test_{deepseek_v41_tilelang_moe,tilelang_moe_column_strips,expert_pool_optimizations}.py
    tests/kernels/quantization/test_deepseek_v41_expert_scale_codes.py
    tests/kernels/attention/test_deepseek_v41_{tilelang,candidate_blocks,ced_replay}.py
    tests/kernels/quantization/test_deepseek_v41_{tilelang_vocab,tilelang_linear,tilelang_wo,block_scale_words}.py
    tests/kernels/test_deepseek_v41_{tilelang_pdl,tilelang_iket,tilelang_metadata,tilelang_ced,tilelang_cache_writer,postload_startup}.py
    tests/kernels/test_prepare_memory_awareness.py tests/test_lite.py tests/models/test_deepseek_v4_1_compressor.py
    tests/model_executor/test_custom_op_boundary.py tests/v1/spec_decode/test_dspark_v41_gathered_markov.py
    tests/v1/worker/test_{dspark_greedy_markov,prepare_kernels,display_carveout,blast_radius}.py)
[[ -n ${FILES:-} ]] && read -ra files <<< "$FILES"
run() {  # NAME PACKAGE FILE
    docker run --rm --name "mma-$(basename "$out")-$1" --gpus all --ipc host --network none --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
        --memory 60g -w /w/packages/spark_ds41 -v "$PWD:/w:ro" -v "$2:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
        -v "$2:/w/packages/spark_ds41/spark_ds41:ro" -v "$HOME/mma-throughput/tilelang-tests:/c/tilelang" -e TILELANG_CACHE_DIR=/c/tilelang \
        -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
        --entrypoint python3 "$image" -m pytest -q -p no:cacheprovider "$3" > "$out/$1.log" 2>&1
    local code=$?; echo "$(date -u +%T) $1 exit $code $(tail -1 "$out/$1.log" | cut -c1-160)"; return $code
}
one() {
    local name; name=$(basename "$1" .py)
    run "$name" "$PWD/packages/spark_ds41/spark_ds41" "$1" || run "$name--base" "$HOME/mma-throughput/base/packages/spark_ds41/spark_ds41" "$1"
}
for f in "${files[@]}"; do
    [[ -e packages/spark_ds41/$f ]] || { echo "missing $f"; continue; }
    while (( $(jobs -rp | wc -l) >= ${JOBS:-4} )); do wait -n; done
    touch ~/mma-throughput/working; one "$f" &
done
wait
