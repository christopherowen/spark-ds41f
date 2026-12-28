#!/usr/bin/env bash
# unit.sh OUTFILE [PYTEST ARGUMENTS]: the unit tests of the checked-out spark_ds41 in the image. No engine may run.
set -uo pipefail
out=$(realpath "$1"); shift
cd "$(git rev-parse --show-toplevel)"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $# )) || set -- tests/test_native_reader_failures.py tests/test_expert_guess.py tests/kernels/moe tests/models/deepseek_v4_1/test_expert_hotlist_and_fast_lookahead.py
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
mkdir -p cache/send-guesses-jit
docker run --rm --name send-guesses-unit --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
    --memory 100g --memory-swap 100g -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/packages/spark_ds41/tests:/t/tests:ro" -v "$PWD/cache/send-guesses-jit:/cache" -w /t -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 \
    -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 --entrypoint python3 \
    "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" -m pytest -p no:cacheprovider -q -x --maxfail=20 "$@" > "$out" 2>&1
echo "exit $?" | tee -a "$out"; tail -30 "$out"
