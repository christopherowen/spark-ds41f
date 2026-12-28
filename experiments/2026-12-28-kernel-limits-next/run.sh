#!/usr/bin/env bash
# run.sh OUT.jsonl TOOL.py [ARG...]   one timing tool in the image, with this checkout's package; on a node held for it
# run.sh OUT.txt test [PYTEST ARG...] the package's tests
# run.sh all                          every test and timing of this record, into runs/; a kernel whose tests fail is not timed
# MODEL_DIR=a snapshot in the Hub cache: tile_heights.py times the checkpoint's experts
# SPARKNET_TREE=a SparkNet tree to use instead of the image's: slot_table.py needs one with sparknet/oneshot/host_memory.py
set -uo pipefail
out=$(realpath -m "$1")
cd "$(git -C "$(dirname "$(realpath "$0")")" rev-parse --show-toplevel)" || exit 1
here=$PWD/experiments/2026-12-28-kernel-limits-next
if [[ $1 == all ]]; then
    # UNTIL=<epoch seconds>: no part starts after it, and the part that runs then is ended
    again() {
        local left=$(( ${UNTIL:-$(( $(date +%s) + 7200 ))} - $(date +%s) ))
        (( left > 60 )) || { echo "$(date -u +%T) no time left for $1"; exit 3; }
        timeout "$left" "$here/run.sh" "$here/runs/$1" "${@:2}"; local code=$?
        echo "$(date -u +%T) $1 ended with $code"
        (( code == 124 )) && docker rm -f kernel-limits-next > /dev/null 2>&1
        return $code
    }
    passed() { again "$1" test tests/kernels/attention/test_deepseek_v41_tilelang.py -k "$2" && grep -Eq '[0-9]+ passed' "$here/runs/$1"; }
    passed tests-attention.txt sparse_mla && attention=1; passed tests-index.txt "indexer or topk" && index=1
    [[ ${attention:-} ]] && again attention.jsonl attention_pair.py 16 24 32 64
    [[ ${index:-} ]] && again index.jsonl index_routes.py plan 524288 && again index-candidates.jsonl index_routes.py plan 1048576 candidates
    for sparks in 1 4 3 2; do again "tiles-$sparks.jsonl" tile_heights.py "$sparks"; done
    exit 0
fi
tool=$2; shift 2
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} base=3474b662da9 tools=$PWD/experiments/2026-12-28-kernel-limits-by-shape/tools
model=${MODEL_DIR:-$(ls -d "$HOME"/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/ 2>/dev/null | head -1)}
[[ -n $model ]] || { echo "no checkpoint: set MODEL_DIR"; exit 1; }
work=$HOME/kernel-limits-next; mkdir -p "$(dirname "$out")" "$work/tilelang" "$work/base" "$work/cache"
for name in indexer sparse_mla; do
    git show "$base:packages/spark_ds41/spark_ds41/tilelang/$name.py" > "$work/base/$name.py" || exit 1
done
box=(docker run --rm --name kernel-limits-next --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 100g
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$tools:/b:ro" -v "$here/tools:/n:ro" -v "$work/base:/base:ro"
    -v "$(dirname "$out"):/out" -v "$HOME/.cache/huggingface/hub:$HOME/.cache/huggingface/hub:ro" -e MODEL_DIR="${model%/}" -e EXPERT_LAYER="${EXPERT_LAYER:-20}"
    -v "$work/tilelang:/c" -v "$work/cache:/x" -e XDG_CACHE_HOME=/x -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/c -e AB_BLOCKS="${AB_BLOCKS:-6}"
    -e PYTHONPATH=/n:/b:/w/packages/spark_ds41:/opt/spark-ds41f/candidate/vllm -w /w/packages/spark_ds41 --entrypoint python3)
if [[ -n ${SPARKNET_TREE:-} ]]; then
    box=("${box[@]:0:3}" -v "$(realpath "$SPARKNET_TREE"):/sparknet:ro" "${box[@]:3}")
    box=("${box[@]/#PYTHONPATH=/PYTHONPATH=/sparknet:}")
fi
if [[ $tool == test ]]; then
    "${box[@]}" "$image" -m pytest -q -p no:cacheprovider "$@" 2>&1 | tee "$out"
else
    "${box[@]}" -e AB_OUT="/out/$(basename "$out")" "$image" "/n/$tool" "$@" 2>&1 | tee "${out%.jsonl}.txt"
fi
