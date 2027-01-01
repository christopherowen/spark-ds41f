#!/usr/bin/env bash
# measure.sh OUT.txt python|rust [option ...]: what an API server holds after ever longer texts, without an engine: client.py against `vllm launch render` (Python, as it is served, patch 0062 included)
# or `vllm-rs render` (Rust, the file in RUST). Both run in the served image, on the same CPUs, with the two MALLOC settings of config/cluster.json. About a minute each, five cores, 12 GiB.
# For a node where nothing is timed. Touches only its own container, which goes when it ends.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
image=${IMAGE:-spark-ds41f:exp-candidate-92-r7} hub=$HOME/.cache/huggingface/hub model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214 name=rust-api-$$ out=$1 kind=$2 server=${SERVER_CPUS:-8,9}; shift 2
snapshot=/hub/$model/snapshots/$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
common="$snapshot --served-model-name m --host 127.0.0.1 --port 8100 --tokenizer-mode deepseek_v41 --max-model-len 1048576"
case $kind in
    python) run="python3 -m vllm.entrypoints.cli.main launch render $common --renderer-num-workers ${WORKERS:-8} $*" mount=() ;;
    rust) run="/vllm-rs render $common $*" mount=(-v "${RUST:?the vllm-rs file}:/vllm-rs:ro") ;;
    *) echo "python or rust" >&2; exit 2 ;;
esac
trap 'docker rm -fv "$name" > /dev/null 2>&1' EXIT
docker run -d --name "$name" --init --pull=never --network=none --gpus all --cpuset-cpus="${CPUS:-5-9}" --memory=12g --memory-swap=12g "${mount[@]}" -v "$here:/m:ro" -v "$PWD/docs:/texts:ro" -v "$hub/$model:/hub/$model:ro" \
    -e VLLM_CONTAINER_CPUSET="${CPUS:-5-9}" -e MALLOC_ARENA_MAX=2 -e MALLOC_MMAP_THRESHOLD_=1048576 -e MIMALLOC_PURGE_DELAY=0 -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -w /opt/spark-ds41f/candidate/vllm --entrypoint bash "$image" -c "echo \$\$ > /tmp/pid; exec taskset -c $server $run" > /dev/null || exit 1
for i in $(seq 90); do
    docker exec "$name" python3 -c 'import urllib.request as u; u.urlopen("http://127.0.0.1:8100/health", timeout=2)' 2> /dev/null && break
    [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]] || { docker logs "$name" 2>&1 | tail -30; exit 1; }; sleep 2
done
given=$(docker exec "$name" grep -c GiveMemoryBack vllm/entrypoints/serve/middleware/register.py)
{ echo "$(hostname), $(uname -r), $(git log -1 --format=%h), $image, $kind, memory given back in the image: ${given:-0}, server on CPUs $server, options: ${*:-none}"; timeout 600 docker exec "$name" bash -c "taskset -c ${CLIENT_CPUS:-5-7} python3 /m/client.py http://127.0.0.1:8100 m /texts \$(cat /tmp/pid)"; echo "client: exit $?"; } 2>&1 | tee "$out"
docker logs "$name" 2>&1 | grep -iE "error|traceback|panic" | head -5
