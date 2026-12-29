#!/usr/bin/env bash
# repeat.sh NAME COMMIT cold|warm TIMES [load]: repeat.py in one container of 12 GiB
set -uo pipefail
cd ~/proven-tests/repo; name=$1 commit=$(git rev-parse --verify "$2^{commit}") cache=$3 times=$4; shift 4
hub=$HOME/.cache/huggingface/hub model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214 g=$HOME/proven-tests/grammar
from=$(mktemp -d "$PWD/cache/unit-XXXXXX"); git archive "$commit" packages/spark_ds41 | tar -x -C "$from"
tile=$g/cache-warm; [[ $cache == cold ]] && tile=$g/cache-$name; mkdir -p "$tile"
(( $(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo) > 44 )) || { echo "too little memory"; exit 3; }
echo "== $name ${commit:0:11} $cache $* $(date -u +%T)"
docker run --rm --name "proven-unit-$name" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus=5-9 --memory=12g --memory-swap=12g --pids-limit=4096 \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$from/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" -v "$g:/g:ro" -v "$tile:/tile" \
    -w /opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm -e HF_HUB_OFFLINE=1 \
    -e TILELANG_CACHE_DIR=/tile ${EXTRA:-} -e OMP_NUM_THREADS=5 --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" /g/repeat.py "$times" "$@" > "$g/$name.txt" 2>&1
echo "exit $? $(date -u +%T): $(tail -1 "$g/$name.txt" | cut -c1-200)"; rm -rf "$from"
