#!/usr/bin/env bash
# block_size.sh FOLDER COMMIT [TURNS [GIB]]: block_size.py with that commit's spark_ds41 in the image; 12 minutes at most, only on a node without a container.
set -uo pipefail
out=$(realpath -m "$1") commit=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd) repo=$(git rev-parse --show-toplevel); mkdir -p "$out"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
from=$(mktemp -d); trap 'rm -rf "$from"' EXIT
git -C "$repo" archive "$commit" packages/spark_ds41 | tar -x -C "$from" || exit 1
timeout 720 docker run --rm --name block-size-kernels --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --cap-add SYS_ADMIN \
    --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    -v "$from/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$here/block_size.py:/t/block_size.py:ro" -v "$out:/out" \
    -w /t -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" block_size.py /out/turns.jsonl "$@" > "$out/output.txt" 2>&1
code=$?
echo "commit $commit, exit $code, $(date -u +%FT%TZ)" | tee -a "$out/output.txt"
tail -n 25 "$out/output.txt" | cut -c1-400
exit $code
