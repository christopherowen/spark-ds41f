#!/usr/bin/env bash
# slot.sh HH:MM   Until HH:MM (UTC): unit tests and the check of a layer's ways side by side, then the launch order with nothing beside it.
# Everything under ~/kernel-timings, ~/kernel-limits and ~/kernel-limits-b; containers kernel-limits and kernel-limits-b
set -uo pipefail
end=$(date -u -d "$1" +%s) top=$HOME/kernel-timings; export IMAGE=spark-ds41f:exp-candidate-91-r12 AB_BLOCKS=5
docker image inspect "$IMAGE" > /dev/null || exit 1
[[ -z $(docker ps -q) && -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] || { echo "node is not empty, nothing started"; docker ps --format '{{.Names}} {{.Status}}'; exit 1; }
mkdir -p "$top/out"
[[ -d $top/repo ]] || { git init -q "$top/repo"; git -C "$top/repo" remote add origin "$(git -C ~/projects/spark-ds41f remote get-url origin)"; }
tree() {  # tree NAME REF   a checkout of REF with today's timing tools
    git -C "$top/repo" fetch -q --depth 1 origin "$2" || return 1
    if [[ -d $top/$1 ]]; then git -C "$top/$1" checkout -q -f --detach FETCH_HEAD; else git -C "$top/repo" worktree add -q --detach "$top/$1" FETCH_HEAD; fi || return 1
    [[ $1 == room ]] || cp -r "$top"/room/experiments/{2026-12-29-room-in-prompt-kernels,2026-12-28-kernel-limits-by-shape} "$top/$1/experiments/"
    echo "$1 $(git -C "$top/$1" log -1 --format=%h)"
}
b=refs/heads/exp/2026-12-29
tree room $b-room-in-prompt-kernels && tree join $b-copy-and-read-ahead && tree strips $b-prompt-tiles-in-strips && tree scratch $b-prompt-scratch-once && tree joint $b-kernels-with-read-ahead \
    && tree r18 274d3c7a116e040a8be6edcfb924399c4bac119f && tree r4-6 8705c124767912c660fdd629adf10a6c91c36934 || exit 1
mkdir -p "$top/second"; for t in room r18 r4-6; do  # the runner under another name, so that two can run
    sed -e 's/--name kernel-limits/--name kernel-limits-b/' -e 's#\$HOME/kernel-limits#$HOME/kernel-limits-b#' "$top/$t/experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh" > "$top/second/$t.sh"; done
step() {  # step LANE CHECKOUT NAME MINUTES ARG...   one call of the runner
    local lane=$1 at=$2 name=$3 most=$(($4 * 60)) left=$((end - $(date -u +%s) - 45)) code run=experiments/2026-12-28-kernel-limits-by-shape/tools/run.sh box=kernel-limits; shift 4
    [[ $lane == b ]] && run=$top/second/$at.sh box=kernel-limits-b
    ((left < 60)) && { echo "$(date -u +%T) $name: no time left"; return; }
    ((most > left)) && most=$left
    echo "$(date -u +%T) $name (at most $most s)"
    (cd "$top/$at" && timeout -k 10 "$most" bash "$run" "$top/out/$name" "$@" > "$top/out/$name.log" 2>&1 < /dev/null); code=$?
    docker rm -f $box > /dev/null 2>&1; echo "$(date -u +%T) $name ended with $code: $(tail -1 "$top/out/$name.log" | cut -c1-200)"
}
export BASE_COMMIT=HEAD BASE_FILES=moe
k=tests/kernels order="-p tests.kernels.deepseek_v41_pdl_sources" tool=2026-12-29-room-in-prompt-kernels/expert_kernels.py
model=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/* 2>/dev/null | head -1)
(
    step a join join-strips.txt 8 test $order $k/moe/test_tilelang_moe_column_strips.py
    step a join join-slots.txt 8 test $k/moe/test_deepseek_v41_expert_slots.py $k/moe/test_expert_pool_prefill_plan.py $k/moe/test_expert_pool_optimizations.py $k/moe/test_expert_pool_fast_decode.py
    step a strips strips-new.txt 8 test -x $k/moe/test_tilelang_moe_column_strips.py -k "prompt_alone or prompt_strips or four_sparks" tests/models/test_shared_experts_stream.py
    step a joint joint-mhc.txt 6 test $order $k/test_deepseek_v41_tilelang_mhc.py
    step a joint joint-reads.txt 4 test $k/moe/test_expert_pool_prefill_plan.py tests/test_native_reader_failures.py
    step a strips strips-file.txt 6 test $order $k/moe/test_tilelang_moe_column_strips.py tests/models/test_shared_experts_stream.py
    step a strips strips-order.txt 6 test $order $k/test_deepseek_v41_tilelang_pdl.py $k/test_deepseek_v41_tilelang_constant_reads.py tests/v1/worker/test_prepare_kernels.py
    step a strips strips-moe.txt 6 test $k/moe/test_deepseek_v41_tilelang_moe.py $k/moe/test_tp12_vision_and_mem.py
    step a scratch scratch-file.txt 5 test $k/moe/test_tilelang_moe_column_strips.py
) & first=$!
(
    export MODEL_DIR=$model
    step b room steady.jsonl 8 $tool steady
    step b room agree.jsonl 6 $tool agree
    step b r4-6 agree-r4-6.jsonl 5 $tool agree
    step b r18 agree-r18.jsonl 5 $tool agree
) & second=$!
wait $first $second
until [[ -z $(docker ps -q) ]]; do (( end - $(date -u +%s) < 120 )) && break; sleep 3; done  # timings only with nothing else on the node
[[ -z $(docker ps -q) ]] && MODEL_DIR=$model step a room discard.jsonl 5 $tool discard
[[ -z $(docker ps -q) ]] && MODEL_DIR=$model step a room panels-2.jsonl 8 $tool panels 2048 4096 8192 16384 32816
echo "$(date -u +%T) SLOT ENDED"
