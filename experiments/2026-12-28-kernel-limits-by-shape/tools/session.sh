#!/usr/bin/env bash
# session.sh OUTDIR count|tests|timings|second|tiers...   the runs of this record in order, on a node held for it, from a clean checkout of the branch
# count: checkpoint weights outside the 12-bit window. tests: kernel tests of the changed files, four at once; a file that fails runs again with the
# base commit's package. timings: every driver, one after another, nothing else on the node.
set -uo pipefail
out=$(realpath -m "$1"); shift; mkdir -p "$out"; cd "$(git rev-parse --show-toplevel)"
root=$PWD here=$PWD/experiments/2026-12-28-kernel-limits-by-shape image=${IMAGE:-spark-ds41f:exp-candidate-91-r7} work=$HOME/kernel-limits
say() { echo "$(date -u +%T) $*" | tee -a "$out/session.log"; }
say "commit $(git rev-parse --short HEAD) image $image steps $*"
files=(tests/kernels/attention/test_deepseek_v41_{tilelang,candidate_blocks}.py tests/kernels/quantization/test_deepseek_v41_{tilelang_vocab,tilelang_linear,tilelang_wo,block_scale_words}.py
    tests/kernels/test_deepseek_v41_{tilelang_front,tilelang_mhc,tilelang_dspark_context,tilelang_engram,engram_rows,tilelang_pdl,tilelang_metadata,postload_startup}.py
    tests/kernels/test_prepare_memory_awareness.py tests/kernels/moe/test_deepseek_v41_{expert_slots,tilelang_router,tilelang_moe}.py tests/test_lite.py
    tests/kernels/moe/test_{tilelang_moe_column_strips,expert_pool_prefill_plan}.py tests/models/test_deepseek_v4_1_sp_prefill.py tests/model_executor/test_tensor_parallel_padding.py
    tests/models/test_deepseek_v4_1_{attention,compressor,engram}.py tests/v1/worker/test_{dspark_greedy_markov,prepare_kernels}.py)
run() {  # NAME PACKAGE_ROOT FILE
    docker run --rm --name "limits-$1" --gpus all --ipc host --network none --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 60g \
        -w /w/packages/spark_ds41 -v "$root:/w:ro" -v "$2:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$2:/w/packages/spark_ds41/spark_ds41:ro" \
        -v "$work/tilelang-tests:/c" -e TILELANG_CACHE_DIR=/c -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
        --entrypoint python3 "$image" -m pytest -q -p no:cacheprovider "$3" > "$out/test-$1.log" 2>&1
    local code=$?; say "$1 exit $code $(tail -1 "$out/test-$1.log" | cut -c1-160)"; return $code
}
both() {
    local name; name=$(basename "$1" .py)
    run "$name" "$root/packages/spark_ds41/spark_ds41" "$1" || run "$name--base" "$work/base-tree/packages/spark_ds41/spark_ds41" "$1"
}
timing() {  # NAME DRIVER [ARG...]
    local name=$1; shift
    say "start $name"; bash "$here/tools/run.sh" "$out/$name.jsonl" "$@" > /dev/null 2>&1; say "$name exit $? $(grep -c DIFFERENT "$out/$name.txt") different, $(tail -1 "$out/$name.txt" | cut -c1-140)"
}
for step in "$@"; do
    case $step in
    count)
        hub=$HOME/.cache/huggingface/hub model=$hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe
        docker run --rm --name limits-count --gpus all --network none -v "$HOME/.cache/huggingface:$HOME/.cache/huggingface:ro" -v "$here/tools:/b:ro" --entrypoint python3 "$image" \
            /b/exceptions.py "$model" 2>&1 | tee "$out/exceptions.txt";;
    tests)
        mkdir -p "$work/tilelang-tests" "$work/base-tree"; git archive 3110838d417 packages/spark_ds41 | tar -x -C "$work/base-tree"
        for f in "${files[@]}"; do
            [[ -e packages/spark_ds41/$f ]] || { say "missing $f"; continue; }
            while (( $(jobs -rp | wc -l) >= 4 )); do wait -n; done
            both "$f" &
        done
        wait;;
    timings)
        timing small small_rows.py; timing context context_rows.py; timing lookahead lookahead_rows.py; timing rope gemm_rows.py rope; timing packed packed_rows.py
        timing scorer scorer_rows.py score; timing plan scorer_rows.py plan; timing head head_rows.py
        timing gemm-one gemm_rows.py one; timing gemm-four gemm_rows.py four; timing attention mla_rows.py 64 32 24 16;;
    second)  # after the first timings: the changes they led to, and the drivers that had failed
        timing mhc small_rows.py mhc; timing dense scorer_rows.py dense; timing plan-512k scorer_rows.py plan; timing plan-1m scorer_rows.py plan 1048576 candidates
        timing head-tall head_rows.py 130; timing rope gemm_rows.py rope; timing gemm-one gemm_rows.py one; timing gemm-four gemm_rows.py four
        timing score scorer_rows.py score;;
    tiers)
        for sparks in 1 2 3 4; do timing "tiers-$sparks" tiers.py $sparks; timing "expert-tiers-$sparks" expert_tiers.py $sparks; done;;
    esac
done
say done
