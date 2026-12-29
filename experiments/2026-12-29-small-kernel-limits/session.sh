#!/usr/bin/env bash
# session.sh OUT_DIR   the timings, on a node held for it, without an engine; about 10 minutes
set -uo pipefail
out=$(realpath -m "$1"); cd "$(git rev-parse --show-toplevel)"
here=$PWD/experiments/2026-12-29-small-kernel-limits tools=$PWD/experiments/2026-12-28-kernel-limits-by-shape/tools work=$HOME/kernel-limits
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12}
mkdir -p "$out/order" "$work/tilelang" "$work/pragmas"
git show 77e4e1ee75d:experiments/2026-12-28-compiler-pragmas/tools/pairs.py > "$work/pragmas/pairs.py"
timeout "${LIMIT:-900}" docker run --rm --name small-kernel-limits --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 60g \
    -v "$PWD:/w:ro" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$here:/l:ro" -v "$tools:/b:ro" -v "$work/pragmas:/pragmas:ro" \
    -v "$out/order:/order" -v "$work/tilelang:/c" -e TILELANG_CACHE_DIR=/c -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e AB_BLOCKS="${AB_BLOCKS:-5}" \
    -e PAIRS_OUT=/order -e PAIRS_TIME=1 -e PAIRS_COMPARE=2 -e PAIRS_SHAPES=12 -e PYTHONPATH=/l:/b:/w/packages/spark_ds41:/opt/spark-ds41f/candidate/vllm \
    -w /w/packages/spark_ds41 --entrypoint python3 "$image" -m pytest -q -p limits -p no:cacheprovider "${@:2}" 2>&1 | tee "$out/log.txt" | tail -3
