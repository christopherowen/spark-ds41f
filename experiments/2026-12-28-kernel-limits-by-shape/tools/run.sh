#!/usr/bin/env bash
# run.sh OUT.jsonl TOOL.py [ARG...]   one timing tool of this folder, or EXPERIMENT/TOOL.py, in the image, with this checkout's package; on a node held for it
# MODEL_DIR=a snapshot in the Hub cache: expert_routes.py and expert_tiers.py time the checkpoint's experts instead of drawn ones
# run.sh OUT.txt test [PYTEST ARG...]  the package's tests
# run.sh OUT.txt order [PYTEST ARG...] the tests' launches under order.py; results in OUT.txt.d
set -uo pipefail
out=$(realpath -m "$1") tool=$2; shift 2
cd "$(git rev-parse --show-toplevel)"
image=${IMAGE:-spark-ds41f:exp-candidate-91-r7} here=$PWD/experiments/2026-12-28-kernel-limits-by-shape
[[ $tool == order ]] && AB_BLOCKS=${AB_BLOCKS:-4}
work=$HOME/kernel-limits; mkdir -p "$(dirname "$out")" "$work/tilelang" "$work/base"
for name in ${BASE_FILES:-indexer sparse_mla vocab gemm front mhc engram expert_offload norm}; do
    git show "${BASE_COMMIT:-3110838d417}:packages/spark_ds41/spark_ds41/tilelang/$name.py" > "$work/base/$name.py" 2>/dev/null || rm -f "$work/base/$name.py"
done
box=(docker run --rm --name kernel-limits --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 100g
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$here/tools:/b:ro" -v "$PWD/experiments:/n:ro" -v "$work/base:/base:ro" -v "$(dirname "$out"):/out"
    ${MODEL_DIR:+-v "$HOME/.cache/huggingface/hub:$HOME/.cache/huggingface/hub:ro" -e MODEL_DIR="$MODEL_DIR" -e EXPERT_LAYER=${EXPERT_LAYER:-20}} -v "$work/tilelang:/c" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/c -e AB_BLOCKS="${AB_BLOCKS:-10}" -e TURNS="${TURNS:-}"
    -e PYTHONPATH=/b:/w/packages/spark_ds41:/opt/spark-ds41f/candidate/vllm -w /w/packages/spark_ds41 --entrypoint python3 "$image")
if [[ $tool == test ]]; then
    "${box[@]}" -m pytest -q -p no:cacheprovider "$@" 2>&1 | tee "$out"
elif [[ $tool == order ]]; then
    mkdir -p "$out.d" "$work/pragmas"
    git show 77e4e1ee75d:experiments/2026-12-28-compiler-pragmas/tools/pairs.py > "$work/pragmas/pairs.py"
    "${box[@]:0:5}" -v "$work/pragmas:/pragmas:ro" -v "$out.d:/order" -e PAIRS_OUT=/order -e PAIRS_TIME=1 -e PAIRS_COMPARE=2 -e PAIRS_SHAPES="${PAIRS_SHAPES:-4}" \
        "${box[@]:5}" -m pytest -q -p order -p no:cacheprovider "$@" 2>&1 | tee "$out" | tail -3
else
    "${box[@]:0:5}" -e AB_OUT="/out/$(basename "$out")" "${box[@]:5}" "$([[ $tool == */* ]] && echo "/n/$tool" || echo "/b/$tool")" "$@" 2>&1 | tee "${out%.jsonl}.txt"
fi
