#!/usr/bin/env bash
# unit.sh OUTFILE COMMIT [TESTS]: unit tests of that commit's spark_ds41 in the image, with the tests of TESTS_OF if set. No engine may run.
set -uo pipefail
out=$(realpath -m "$1") commit=$2; shift 2; (( $# )) || set -- tests/test_prompt_memory.py
cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")" cache/unit-jit
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 60 * 1048576 )); do sleep 2; done
from=$(mktemp -d "$PWD/cache/unit-XXXXXX"); trap 'rm -rf "$from"' EXIT
git archive "$commit" packages/spark_ds41 | tar -x -C "$from" || exit 1
if [[ -n ${TESTS_OF:-} ]]; then git archive "$TESTS_OF" packages/spark_ds41/tests | tar -x -C "$from" || exit 1; fi
timeout 240 docker run --rm --name middle-prompts-tests --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory=16g --memory-swap=16g \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$from/packages/spark_ds41/tests:/t/tests:ro" \
    -v "$PWD/cache/unit-jit:/cache" -w /t -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" -m pytest -p no:cacheprovider -q "$@" > "$out" 2>&1
code=$?; echo "commit $commit, exit $code" | tee -a "$out"; grep -E "^E  |^FAILED|passed|failed" "$out" | cut -c1-160; exit $code
