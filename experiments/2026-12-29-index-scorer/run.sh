#!/usr/bin/env bash
# run.sh OUT.jsonl RECORD/TOOL.py ARG...   one timing in the image with this checkout's package, on a node that is held for it.
# The method's files (ab.py, base.py) come from exp/2026-12-28-kernel-limits-next, the old kernel from candidate-91's tip.
set -uo pipefail
out=$(realpath -m "$1") tool=$2; shift 2
cd "$(git -C "$(dirname "$(realpath "$0")")" rev-parse --show-toplevel)" || exit 1
image=${IMAGE:-spark-ds41f:exp-candidate-91-r15-locked}
old=ae5f6e5151116c6c68d3d4008a69209018a55e8f method=c9ec99e379743393e12fc5f25fcc8800e3943eaa
work=$HOME/index-scorer; mkdir -p "$(dirname "$out")" "$work"/{tilelang,base,method}
for c in $old $method; do git cat-file -e "$c" 2> /dev/null || git fetch -q origin "$c" || exit 1; done
git show "$old:packages/spark_ds41/spark_ds41/tilelang/indexer.py" > "$work/base/indexer.py" || exit 1
for f in ab.py base.py; do git show "$method:experiments/2026-12-28-kernel-limits-by-shape/tools/$f" > "$work/method/$f" || exit 1; done
docker run --rm --name "${NAME:-index-scorer}" --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --cpuset-cpus "${CORES:-0-19}" --memory "${MEM:-60g}" --memory-swap "${MEM:-60g}" \
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/experiments:/n:ro" -v "$work/method:/b:ro" -v "$work/base:/base:ro" \
    -v "$(dirname "$out"):/out" -v "$work/tilelang:/c" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/c -e AB_BLOCKS="${AB_BLOCKS:-6}" \
    -e AB_OUT="/out/$(basename "$out")" -e PYTHONPATH=/n/2026-12-29-index-scorer:/b:/w/packages/spark_ds41:/opt/spark-ds41f/candidate/vllm -w /w/packages/spark_ds41 --entrypoint python3 "$image" "/n/$tool" "$@" 2>&1 \
    | grep --line-buffered -v TileLang | tee "${out%.jsonl}.txt"
