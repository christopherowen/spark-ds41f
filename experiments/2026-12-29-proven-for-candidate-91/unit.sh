#!/usr/bin/env bash
# unit.sh OUTDIR COMMIT FILE...: unit tests of COMMIT's spark_ds41 in the image, run as a release runs them.
# FILE is a path below packages/spark_ds41, or @NAME for the list NAME.txt beside this script.
# For a node that others use too: one container, CPUS and MEMORY are its limits, and as soon as less than
# KEEP_FREE GiB is available on the node this script stops that container (only its own) and exits with 3.
# Several may run at once: each has its own folder for the tests' files (a volume that goes with the container),
# because pytest empties that folder at its start. The kernel cache is shared.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
out=$(realpath -m "$1") commit=$(git rev-parse --verify "$2^{commit}") || exit 1; shift 2
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} cpus=${CPUS:-0-4,10-14} memory=${MEMORY:-12g} keep=${KEEP_FREE:-32}
name=proven-unit-$$ hub=$HOME/.cache/huggingface/hub model=models--deepseek-ai--DeepSeek-V4.1-Flash-1214
snapshot=$(basename "$(ls -d "$hub/$model"/snapshots/* | head -1)")
[[ ! -e $out ]] || { echo "$out exists"; exit 1; }
mkdir -p "$out" cache/unit-work; from=$(mktemp -d "$PWD/cache/unit-XXXXXX")
trap 'rm -rf "$from"' EXIT
git archive "$commit" packages/spark_ds41 scripts/release_tests config | tar -x -C "$from" || exit 1
files=(); for f in "$@"; do if [[ $f == @* ]]; then mapfile -t -O ${#files[@]} files < "$here/${f#@}.txt"; else files+=("$f"); fi; done
printf '%s\n' "${files[@]}" | python3 -c '
import json, sys
config = json.load(open(sys.argv[1]))
files = ["packages/spark_ds41/" + line.strip() for line in sys.stdin if line.strip()]
print(json.dumps({"files": files, "deselect": config["deselect"]}))' "$from/config/release-tests.json" > "$out/manifest.json"
available() { awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo; }
(( $(available) > keep + 12 )) || { echo "only $(available) GiB available"; exit 3; }
docker run -d --name "$name" --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --cpuset-cpus="$cpus" --memory="$memory" --memory-swap="$memory" --pids-limit=4096 \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$from/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" -v "$from/scripts/release_tests:/b:ro" \
    -v "$out:/out" -v "$PWD/cache/unit-work:/c" -v /c/pytest-tmp-release -v "$hub/$model:/hub/$model:ro" -v "$hub/blobs:/hub/blobs:ro" -w /opt/spark-ds41f/candidate/vllm \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm \
    -e TILELANG_CACHE_DIR=/c/tilelang -e ENGRAM_ROWS_TEST_DIR=/c/engram-rows -e DIRECT_IO_TEST_DIR=/c/direct-io -e READER_TEST_DIR=/c \
    -e DS41F_SNAPSHOT="/hub/$model/snapshots/$snapshot" -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "$image" /b/release_test_runner.py /out/manifest.json /out > /dev/null || exit 1
trap 'docker rm -fv "$name" > /dev/null; rm -rf "$from"' EXIT
code="" low=999
while [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]]; do
    now=$(available); (( now < low )) && low=$now
    if (( now < keep )); then docker kill "$name" > /dev/null; code=3; echo "stopped: only $now GiB available on the node" | tee "$out/stopped.txt"; break; fi
    sleep 1
done
docker logs "$name" > "$out/log.txt" 2>&1
code=${code:-$(docker inspect -f '{{.State.ExitCode}}' "$name")}
echo "commit $commit, image $image, exit $code, lowest available on the node $low GiB" | tee -a "$out/log.txt"
grep -vE "^chunk|^$" "$out/log.txt" | cut -c1-300 | tail -40; exit "$code"
