#!/usr/bin/env bash
# node.sh dgx1|dgx2 HH:MM   my timings or tests on a node handed to me, until HH:MM UTC; everything under ~/kernel-timings, containers kernel-limits and small-kernel-limits
# Started again, it goes on where it was cut: a step that ended with 0 is not repeated, and what a cut or failed step wrote is kept in out/cut-TIME.
set -uo pipefail
node=$1 end=$(date -u -d "$2" +%s) top=$HOME/kernel-timings
export IMAGE=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E 'exp-candidate-91-r(15-locked|12)$' | sort | tail -1)
echo "$(date -u +%T) $node on $(hostname) image $IMAGE end $2"; [[ -n $IMAGE ]] || exit 1
docker ps --format '{{.Names}} {{.Status}}'; nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
[[ -z $(docker ps -q) && -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "node is not empty, nothing started"; exit 1; }
b=exp/2026-12-29
case $node in
    dgx1) names=(kernels-for-the-ring room-in-prompt-kernels dead-expert-rows);;
    dgx2) names=(output-projection-tiles attention-pair-for-candidate-91 small-kernel-limits drafter-head-two-blocks prompt-expert-tiles room-in-prompt-kernels);;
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
    local name=$1 most=$(($2 * 60)) left=$((end - $(date -u +%s) - 45)) code; shift 2
    [[ -e $out/$name.done ]] && { echo "$name: done before"; return; }
    ((left < 60)) && { echo "$(date -u +%T) $name: no time left"; return; }
    ((most > left)) && most=$left
    if compgen -G "$out/$name.*" > /dev/null || [[ -d $out/$name ]]; then
        local cut=$out/cut-$(date -u +%H%M%S); mkdir -p "$cut"; mv "$out/$name".* "$cut/" 2>/dev/null; [[ -d $out/$name ]] && mv "$out/$name" "$cut/"
    fi
    echo "$(date -u +%T) $name (at most $most s)"
    (cd "$top/$at" && timeout -k 10 "$most" "$@" >> "$out/$name.log" 2>&1); code=$?; echo "$(date -u +%T) $name ended with $code"
    ((code == 0)) && touch "$out/$name.done"
    docker rm -f kernel-limits small-kernel-limits > /dev/null 2>&1
}
export BASE_COMMIT=de15338cd45
sources=(-p tests.kernels.deepseek_v41_pdl_sources)  # checks the sources of the kernels that a session launched: the order of waits and reads, and reads of constants
case $node in
dgx1)
    at=kernels-for-the-ring; export BASE_FILES=moe
    t=(tests/kernels/moe/test_deepseek_v41_tilelang_moe.py tests/kernels/moe/test_tilelang_moe_column_strips.py tests/kernels/attention/test_deepseek_v41_tilelang.py
       $(cd "$top/$at/packages/spark_ds41" && git ls-files 'tests/*expert_slots*.py' 'tests/*expert_pool*.py' 'tests/*test_deepseek_v41_tilelang_vocab.py' 'tests/*norm*.py' 'tests/*test_tensor_parallel_padding.py'))
    for f in "${t[@]}"; do step "test-$(basename "$f" .py)" 8 $tool "$out/test-$(basename "$f" .py).txt" test "$f"; tail -1 "$out/test-$(basename "$f" .py).txt"; done
    step test-order 6 $tool "$out/test-order.txt" test "${sources[@]}" tests/kernels/test_deepseek_v41_tilelang_pdl.py tests/kernels/test_deepseek_v41_tilelang_constant_reads.py tests/v1/worker/test_prepare_kernels.py
    tail -1 "$out/test-order.txt"
    at=room-in-prompt-kernels  # the experts without the copy
    step test-copy 10 $tool "$out/test-copy.txt" test "${sources[@]}" tests/kernels/moe/test_tilelang_moe_column_strips.py tests/kernels/moe/test_expert_pool_prefill_plan.py
    tail -4 "$out/test-copy.txt"
    echo "$(date -u +%T) UNIT TESTS ENDED"
    # from here on it is timed: whoever ran tests beside mine has to be gone
    for ((i = 0; i < 40; i++)); do [[ -z $(docker ps -q) ]] && break; sleep 15; done
    [[ -z $(docker ps -q) ]] || { docker ps --format '{{.Names}} {{.Status}}'; echo "not alone, nothing timed"; exit 1; }
    at=dead-expert-rows; unset BASE_FILES
    step dead-rows 25 experiments/2026-12-29-dead-expert-rows/session.sh "$out/dead-rows";;
dgx2)
    export AB_BLOCKS=5
    at=output-projection-tiles; export BASE_FILES=gemm
    step projection-one 3 $tool "$out/projection-one.jsonl" 2026-12-29-output-projection-tiles/wo_a_tiles.py one
    step projection-split 3 $tool "$out/projection-split.jsonl" 2026-12-29-output-projection-tiles/wo_a_tiles.py split
    at=attention-pair-for-candidate-91; export BASE_FILES=sparse_mla
    for heads in 16 64 32 24; do step "pair-$heads" 4 $tool "$out/pair-$heads.jsonl" 2026-12-29-attention-pair/time_pair.py $heads; done
    at=small-kernel-limits
    step small 7 experiments/2026-12-29-small-kernel-limits/session.sh "$out/small" tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/kernels/test_deepseek_v41_tilelang_engram.py
    at=drafter-head-two-blocks; export BASE_FILES=vocab
    step head 4 $tool "$out/head.jsonl" 2026-12-29-drafter-head-two-blocks/head_blocks.py
    step head-test 3 $tool "$out/head-test.txt" test tests/kernels/quantization/test_deepseek_v41_tilelang_vocab.py -k drafter
    at=prompt-expert-tiles; export BASE_FILES=moe
    export MODEL_DIR=  # from here on: the experts' real weights
    MODEL_DIR=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* 2>/dev/null | head -1); echo "model $MODEL_DIR"
    step prompt-4 5 $tool "$out/prompt-4.jsonl" 2026-12-29-prompt-expert-tiles/prompt_tiles.py 4
    step prompt-3 3 $tool "$out/prompt-3.jsonl" 2026-12-29-prompt-expert-tiles/prompt_tiles.py 3
    at=room-in-prompt-kernels; alone=2026-12-29-room-in-prompt-kernels
    step panels 8 $tool "$out/panels.jsonl" $alone/expert_kernels.py panels
    step projections 8 $tool "$out/projections.jsonl" $alone/projections.py output query shared_up shared_down
    step copy 6 $tool "$out/copy.jsonl" $alone/expert_kernels.py copy
    step whole 6 $tool "$out/whole.jsonl" $alone/expert_kernels.py whole;;
esac
echo "$(date -u +%T) done"
