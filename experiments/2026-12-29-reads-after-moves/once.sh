#!/usr/bin/env bash
# once.sh NAME COMMIT SECONDS PYTEST-ARGS...: one pytest run with its whole output; Python's stacks after SECONDS without an end
set -uo pipefail
cd ~/proven-tests/repo; name=$1 commit=$(git rev-parse --verify "$2^{commit}") seconds=$3; shift 3
g=$HOME/proven-tests/grammar; from=$(mktemp -d "$PWD/cache/unit-XXXXXX"); git archive "$commit" packages/spark_ds41 | tar -x -C "$from"
echo "== $name ${commit:0:11} $* $(date -u +%T)"
timeout -k 5 "${LIMIT:-150}" docker run --rm --name "proven-unit-$name" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus="${CPUS:-5-9}" --memory=14g --memory-swap=14g --pids-limit=4096 \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$from/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" -v "$g:/g:ro" -v "$g/cache-warm:/tile" -w /opt/spark-ds41f/candidate/spark_ds41 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm:/g -e HF_HUB_OFFLINE=1 \
    -e TILELANG_CACHE_DIR=/tile ${EXTRA:-} -e OMP_NUM_THREADS=5 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" \
    -m pytest -p no:cacheprovider -q -s -rf --tb=short -o faulthandler_timeout="$seconds" "$@" > "$g/$name.txt" 2>&1
echo "exit $? $(date -u +%T)"; docker rm -f "proven-unit-$name" > /dev/null 2>&1; rm -rf "$from"
