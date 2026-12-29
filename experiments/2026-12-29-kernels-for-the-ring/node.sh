#!/usr/bin/env bash
# node.sh dgx3|dgx2|dgx1|later HH:MM   my timings or tests on a node handed to me, until HH:MM UTC; everything under ~/kernel-timings, containers kernel-limits and small-kernel-limits
set -uo pipefail
node=$1 end=$(date -u -d "$2" +%s) top=$HOME/kernel-timings
export IMAGE=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E 'exp-candidate-91-r(15-locked|12)$' | sort | tail -1)
echo "$(date -u +%T) $node on $(hostname) image $IMAGE end $2"; [[ -n $IMAGE ]] || exit 1
docker ps --format '{{.Names}} {{.Status}}'; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
[[ -z $(docker ps -q) && -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "node is not empty, nothing started"; exit 1; }
b=exp/2026-12-29
case $node in
    dgx3) names=(output-projection-tiles dead-expert-rows);;
    dgx2) names=(attention-pair-for-candidate-91 small-kernel-limits drafter-head-two-blocks prompt-expert-tiles);;
    dgx1) names=(kernels-for-the-ring);;
    later) names=(prompt-expert-tiles);;
    *) exit 1;;
esac
if [[ ! -d $top/repo ]]; then
    git init -q "$top/repo"; git -C "$top/repo" remote add origin "$(git -C ~/projects/spark-ds41f remote get-url origin)"
fi
cd "$top/repo"
git fetch -q --depth 1 origin de15338cd4550ac160afa5b970ad85556c12186b refs/heads/exp/2026-12-28-compiler-pragmas || exit 1
for n in "${names[@]}"; do
    git fetch -q --depth 1 origin "$b-$n" || exit 1
    commit=$(git rev-parse FETCH_HEAD)
    if [[ -d $top/$n ]]; then git -C "$top/$n" checkout -q --detach "$commit"; else git worktree add -q --detach "$top/$n" "$commit"; fi || exit 1
    echo "$n $(git -C "$top/$n" log -1 --format=%h)"
done
out=$top/out; mkdir -p "$out"; tool=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh
step() {  # step NAME MINUTES COMMAND...   in the checkout $at
    local name=$1 most=$(($2 * 60)) left=$((end - $(date -u +%s) - 45)); shift 2
    ((left < 60)) && { echo "$(date -u +%T) $name: no time left"; return; }
    ((most > left)) && most=$left
    echo "$(date -u +%T) $name (at most $most s)"
    (cd "$top/$at" && timeout -k 10 "$most" "$@" >> "$out/$name.log" 2>&1); echo "$(date -u +%T) $name ended with $?"
    docker rm -f kernel-limits small-kernel-limits > /dev/null 2>&1
}
export BASE_COMMIT=de15338cd45
case $node in
dgx3)
    at=output-projection-tiles; export BASE_FILES=gemm AB_BLOCKS=5
    step projection-one 3 $tool "$out/projection-one.jsonl" 2026-12-29-output-projection-tiles/wo_a_tiles.py one
    step projection-split 3 $tool "$out/projection-split.jsonl" 2026-12-29-output-projection-tiles/wo_a_tiles.py split
    at=dead-expert-rows; unset BASE_FILES AB_BLOCKS
    step dead-rows 25 experiments/2026-12-29-dead-expert-rows/session.sh "$out/dead";;
dgx2)
    at=attention-pair-for-candidate-91; export BASE_FILES=sparse_mla AB_BLOCKS=5
    for heads in 16 64 32 24; do step "pair-$heads" 4 $tool "$out/pair-$heads.jsonl" 2026-12-29-attention-pair/time_pair.py $heads; done
    at=small-kernel-limits
    step small 7 experiments/2026-12-29-small-kernel-limits/session.sh "$out/small" tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/kernels/test_deepseek_v41_tilelang_engram.py
    at=drafter-head-two-blocks; export BASE_FILES=vocab
    step head 4 $tool "$out/head.jsonl" 2026-12-29-drafter-head-two-blocks/head_blocks.py
    step head-test 3 $tool "$out/head-test.txt" test tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k drafter;;
dgx1)
    at=kernels-for-the-ring; cd "$top/$at/packages/spark_ds41"; export BASE_FILES=moe
    t=(tests/kernels/moe/test_deepseek_v41_tilelang_moe.py tests/kernels/moe/test_tilelang_moe_column_strips.py tests/kernels/attention/test_deepseek_v41_tilelang.py
       $(git ls-files 'tests/*expert_slots*.py' 'tests/*expert_pool*.py' 'tests/*test_deepseek_v41_tilelang_vocab.py' 'tests/*norm*.py' 'tests/*test_tensor_parallel_padding.py'))
    for f in "${t[@]}"; do step "test-$(basename "$f" .py)" 8 $tool "$out/test-$(basename "$f" .py).txt" test "$f"; tail -1 "$out/test-$(basename "$f" .py).txt"; done
    # last, as it reads the sources of the kernels that were built: the order of reads and waits, and the reads of constants
    step test-order 6 $tool "$out/test-order.txt" test -p tests.kernels.deepseek_v41_pdl_sources tests/kernels/test_deepseek_v41_tilelang_pdl.py tests/kernels/test_deepseek_v41_tilelang_constant_reads.py tests/v1/worker/test_prepare_kernels.py
    tail -1 "$out/test-order.txt";;
later)
    at=prompt-expert-tiles; export BASE_FILES=moe AB_BLOCKS=5
    export MODEL_DIR=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* 2>/dev/null | head -1); echo "model $MODEL_DIR"
    step prompt-4 5 $tool "$out/prompt-4.jsonl" 2026-12-29-prompt-expert-tiles/prompt_tiles.py 4
    step prompt-3 3 $tool "$out/prompt-3.jsonl" 2026-12-29-prompt-expert-tiles/prompt_tiles.py 3;;
esac
echo "$(date -u +%T) done"
