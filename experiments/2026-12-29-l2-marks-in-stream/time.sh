#!/usr/bin/env bash
# time.sh OUTDIR [PROBE...]: time_marks.py on this node with the package of this checkout's HEAD, then each compiled PROBE.
# Nothing else may use the GPU meanwhile. One container, about three minutes.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
out=$(realpath -m "$1"); shift
[[ -z $(docker ps -q) ]] || { echo "another container runs here"; exit 1; }
[[ ! -e $out ]] || { echo "$out exists"; exit 1; }
mkdir -p "$out" cache/unit-work; from=$(mktemp -d "$PWD/cache/unit-XXXXXX"); trap 'rm -rf "$from"' EXIT
git archive HEAD packages/spark_ds41 | tar -x -C "$from" || exit 1
mkdir "$from/probes"; for p in "$@"; do cp "$p" "$from/probes/"; done
docker run --rm --name l2-marks-time --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --cpuset-cpus="${CPUS:-5-9}" --memory=16g --memory-swap=16g \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$from/packages/spark_ds41:/opt/spark-ds41f/candidate/spark_ds41:ro" -v "$here:/e:ro" -v "$from/probes:/p:ro" -v "$PWD/cache/unit-work:/c" \
    -w /opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/spark-ds41f/candidate/spark_ds41 \
    -e TILELANG_CACHE_DIR=/c/tilelang -e CUDA_DEVICE_MAX_CONNECTIONS=32 --entrypoint bash "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" \
    -c 'for p in /p/*; do [[ -x $p ]] && { echo "== ${p##*/}"; "$p"; }; done; echo "== time_marks.py"; python3 /e/time_marks.py' 2>&1 | tee "$out/log.txt"
echo "commit $(git rev-parse HEAD), $(date -u +%FT%TZ), $(hostname)" | tee -a "$out/log.txt"
