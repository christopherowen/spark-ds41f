#!/usr/bin/env bash
# measure.sh OUT.txt [--middleware spark_ds41.api_memory.GiveMemoryBack]: what the API server keeps after very long texts, without an engine and without the change or with it. vLLM wants to see the GPU before it starts; nothing runs on it. About five minutes, five cores, 12 GiB.
# The two MALLOC settings are those of config/cluster.json; VLLM_CONTAINER_CPUSET is what the served API server sets before it narrows its own CPUs. For a node where nothing is timed. Touches only its own container, which goes when it ends.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} hub=$HOME/.cache/huggingface/hub model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214 name=api-memory-$$ out=$1 server=${SERVER_CPUS:-8,9}; shift
snapshot=/hub/$model/snapshots/$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
trap 'docker rm -fv "$name" > /dev/null 2>&1' EXIT
docker run -d --name "$name" --init --pull=never --network=none --gpus all --cpuset-cpus="${CPUS:-5-9}" --memory=12g --memory-swap=12g \
    -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$here:/m:ro" -v "$PWD/docs:/texts:ro" \
    -v "$PWD/experiments/2026-12-27-candidate-91/vllm-shared-vocabulary:/p:ro" -v "$hub/$model:/hub/$model:ro" -w /opt/spark-ds41f/candidate/vllm \
    -e VLLM_CONTAINER_CPUSET="${CPUS:-5-9}" -e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=1048576 -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/vllm --entrypoint bash "$image" -c "
        patch -s -p1 < /p/0061-*.patch || exit 9
        exec taskset -c $server python3 /m/server.py launch render $snapshot --served-model-name m --host 127.0.0.1 --port 8100 --tokenizer-mode deepseek_v41 --renderer-num-workers ${WORKERS:-8} --max-model-len 1048576 $*" > /dev/null || exit 1
for i in $(seq 90); do
    docker exec "$name" python3 -c 'import urllib.request as u; u.urlopen("http://127.0.0.1:8100/health", timeout=2)' 2> /dev/null && break
    [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]] || { docker logs "$name" 2>&1 | tail -30; exit 1; }; sleep 2
done
{ echo "$(hostname), $(uname -r), $(git log -1 --format=%h), $image, ${WORKERS:-8} workers, server on CPUs $server, options: ${*:-none}"; timeout 900 docker exec -e SERVER_CPUS="$server" "$name" taskset -c "${CLIENT_CPUS:-5-7}" python3 /m/client.py m /texts; echo "client: exit $?"; } 2>&1 | tee "$out"
docker logs "$name" 2>&1 | grep -iE "error|traceback" | head -5
