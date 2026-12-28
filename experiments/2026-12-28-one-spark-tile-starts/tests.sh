#!/usr/bin/env bash
# shards.sh OUTDIR   the package's tests of ~/kernel-limits-next/stack, one container a group of files
set -uo pipefail
out=$1; mkdir -p "$out"; S=~/kernel-limits-next/stack W=~/kernel-limits-next T=tests/kernels/moe
model=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/ | head -1)
rest=$(cd $S/packages/spark_ds41 && find tests -name test_prepare_kernels.py -o -name test_deepseek_v4_1_sp_prefill.py -o -name test_deepseek_v41_sp_project_reduce_scatter.py | tr '\n' ' ')
echo "rest: $rest"
shard() {
    local name=$1; shift
    mkdir -p "$W/shard-cache/$name"; cp -r "$W/tilelang" "$W/shard-cache/$name/c"; cp -r "$W/cache" "$W/shard-cache/$name/x"
    docker run --rm --name "kernel-limits-next-$name" --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 16g --memory-swap 16g \
        -v "$S:/w:ro" -v "$S/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v ~/.cache/huggingface/hub:"$HOME/.cache/huggingface/hub:ro" -e MODEL_DIR="${model%/}" \
        -v "$W/shard-cache/$name/c:/c" -v "$W/shard-cache/$name/x:/x" -e XDG_CACHE_HOME=/x -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/c \
        -e PYTHONPATH=/w/packages/spark_ds41:/opt/spark-ds41f/candidate/vllm -w /w/packages/spark_ds41 --entrypoint python3 spark-ds41f:exp-candidate-91-r12 \
        -m pytest -q -p no:cacheprovider "$@" > "$out/$name.txt" 2>&1
    echo "$(date -u +%T) $name ended with $?: $(tail -1 "$out/$name.txt")"
}
ids=$(cd $S/packages/spark_ds41 && grep -oE '^def test_[a-z0-9_]+' $T/test_deepseek_v41_tilelang_moe.py | cut -c5- | sort -u)
half() { awk -v k="$1" 'NR%3==k' <<< "$ids" | sed "s|^|$T/test_deepseek_v41_tilelang_moe.py::|"; }
shard moe-0 $(half 0) & shard moe-1 $(half 1) & shard moe-2 $(half 2) &
shard slots $T/test_deepseek_v41_expert_slots.py $T/test_expert_pool_prefill_plan.py &
shard router $T/test_deepseek_v41_tilelang_router.py &
shard strips $T/test_tilelang_moe_column_strips.py &
shard pool $T/test_expert_pool_fast_decode.py $T/test_expert_pool_optimizations.py &
shard small $T/test_expert_start_without_reading.py $T/test_expert_first_fill.py $T/test_tp12_vision_and_mem.py $T/test_expert_idle_reads.py $T/test_moe_output_outlives_workspace.py &
shard rest $rest &
wait; echo "$(date -u +%T) shards done"
