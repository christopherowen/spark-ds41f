#!/usr/bin/env bash
# run.sh OUT.jsonl TOOL.py [ARG...]   one timing tool in the image, with this checkout's package; on a node held for it
# run.sh OUT.txt test [PYTEST ARG...] the package's tests
# run.sh all                          the tests, then every timing of this record, into runs/
# MODEL_DIR=a snapshot in the Hub cache: tile_heights.py times the checkpoint's experts
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
here=$PWD/experiments/2026-12-28-kernel-limits-next
if [[ $1 == all ]]; then
    again() { "$here/run.sh" "$here/runs/$1" "${@:2}" || exit 1; }
    again tests.txt test tests/kernels/attention/test_deepseek_v41_tilelang.py -k "sparse_mla or indexer"
    grep -Eq '[0-9]+ passed' "$here/runs/tests.txt" && ! grep -Eq '[0-9]+ (failed|error)' "$here/runs/tests.txt" || exit 1
    again attention.jsonl attention_segments.py 64 32 24 16
    again index.jsonl index_routes.py plan 524288
    again index-candidates.jsonl index_routes.py plan 1048576 candidates
    for sparks in 1 2 3 4; do again "tiles-$sparks.jsonl" tile_heights.py "$sparks"; done
    exit 0
fi
out=$(realpath -m "$1") tool=$2; shift 2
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
if [[ $tool == test ]]; then
    "${box[@]}" "$image" -m pytest -q -p no:cacheprovider "$@" 2>&1 | tee "$out"
else
    "${box[@]}" -e AB_OUT="/out/$(basename "$out")" "$image" "/n/$tool" "$@" 2>&1 | tee "${out%.jsonl}.txt"
fi
