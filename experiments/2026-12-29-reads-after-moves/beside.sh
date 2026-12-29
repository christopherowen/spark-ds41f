#!/usr/bin/env bash
# beside.sh NAME COMMIT TIMES load|quiet TEST...: beside.py in one container of 14 GiB
set -uo pipefail
cd ~/proven-tests/repo; name=$1 commit=$(git rev-parse --verify "$2^{commit}"); shift 2
g=$HOME/proven-tests/grammar; from=$(mktemp -d "$PWD/cache/unit-XXXXXX"); git archive "$commit" packages/spark_ds41 | tar -x -C "$from"
(( $(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo) > 40 )) || { echo "too little memory"; exit 3; }
echo "== $name ${commit:0:11} $* $(date -u +%T)"
docker run --rm --name "proven-unit-$name" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus="${CPUS:-5-9}" --memory=14g --memory-swap=14g --pids-limit=4096 \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$from/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" -v "$g:/g:ro" -v "$g/cache-warm:/tile" \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm:/g -e HF_HUB_OFFLINE=1 \
    -e TILELANG_CACHE_DIR=/tile ${EXTRA:-} -e OMP_NUM_THREADS=5 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" /g/beside.py "$@" > "$g/$name.txt" 2>&1
echo "exit $? $(date -u +%T): $(tail -1 "$g/$name.txt" | cut -c1-200)"; rm -rf "$from"
