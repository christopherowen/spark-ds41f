#!/usr/bin/env bash
# run.sh OUT.jsonl TOOL.py [ARG...]   one timing tool in the image, with this checkout's package; on a node held for it
# run.sh OUT.txt test [PYTEST ARG...]  the package's tests
set -uo pipefail
out=$(realpath -m "$1") tool=$2; shift 2
cd "$(git rev-parse --show-toplevel)"
image=${IMAGE:-spark-ds41f:exp-candidate-91-r7} here=$PWD/experiments/2026-12-28-kernel-limits-by-shape
work=$HOME/kernel-limits; mkdir -p "$(dirname "$out")" "$work/tilelang" "$work/base"
for name in ${BASE_FILES:-indexer sparse_mla vocab gemm front mhc engram}; do
    git show "3110838d417:packages/spark_ds41/spark_ds41/tilelang/$name.py" > "$work/base/$name.py" 2>/dev/null || rm -f "$work/base/$name.py"
done
box=(docker run --rm --name kernel-limits --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 100g
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$here/tools:/b:ro" -v "$work/base:/base:ro" -v "$(dirname "$out"):/out"
    -v "$work/tilelang:/c" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/c -e AB_BLOCKS="${AB_BLOCKS:-10}"
    -e PYTHONPATH=/b:/w/packages/spark_ds41:/opt/spark-ds41f/candidate/vllm -w /w/packages/spark_ds41 --entrypoint python3 "$image")
if [[ $tool == test ]]; then
    "${box[@]}" -m pytest -q -p no:cacheprovider "$@" 2>&1 | tee "$out"
else
    "${box[@]:0:5}" -e AB_OUT="/out/$(basename "$out")" "${box[@]:5}" "/b/$tool" "$@" 2>&1 | tee "${out%.jsonl}.txt"
fi
