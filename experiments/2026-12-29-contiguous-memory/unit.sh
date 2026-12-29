#!/usr/bin/env bash
# unit.sh OUTFILE COMMIT TESTS...: unit tests of that commit's packages/spark_ds41 in the image, in a container of 16 GiB, 4 minutes at most.
# From any checkout of the repository that has COMMIT. It does not start if a container runs on the node.
set -uo pipefail
out=$(realpath -m "$1") commit=$2; shift 2
repo=$(git rev-parse --show-toplevel); mkdir -p "$(dirname "$out")"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
from=$(mktemp -d); trap 'rm -rf "$from"' EXIT
git -C "$repo" archive "$commit" packages/spark_ds41 | tar -x -C "$from" || exit 1
package=$from/packages/spark_ds41
timeout 240 docker run --rm --name contiguous-memory-tests --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined --memory=16g --memory-swap=16g -v "$package/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$package/tests:/t/tests:ro" -w /t -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 \
    --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" -m pytest -p no:cacheprovider -q -rfE "$@" > "$out" 2>&1
code=$?
echo "commit $commit, exit $code, $(date -u +%FT%TZ)" | tee -a "$out"
grep -E "^E  |^FAILED|^ERROR|passed|failed" "$out" | cut -c1-200
exit $code
