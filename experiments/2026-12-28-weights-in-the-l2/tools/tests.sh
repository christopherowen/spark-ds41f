#!/usr/bin/env bash
# Unit tests of the package in the engine's image: tests.sh OUT.txt TEST ... (paths under packages/spark_ds41/tests)
# OLD_FILL=1 puts the base commit's prefetch kernel in place: the test of the arriving lines must fail with it.
set -uo pipefail
mkdir -p "$(dirname "$1")"; out=$(realpath "$1"); shift; cd "$(git rev-parse --show-toplevel)"
image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} site=/usr/local/lib/python3.14/dist-packages/spark_ds41
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
mkdir -p cache/weights-in-the-l2/tilelang
over=(); if [[ ${OLD_FILL:-} ]]; then
    git show 3110838d417:packages/spark_ds41/spark_ds41/tilelang/l2_prefetch_kernel.py > cache/weights-in-the-l2/l2_prefetch_kernel_before.py || exit 1
    # pytest runs in /src and imports the package from there.
    for at in "$site" /src/spark_ds41; do over+=(-v "$PWD/cache/weights-in-the-l2/l2_prefetch_kernel_before.py:$at/tilelang/l2_prefetch_kernel.py:ro"); done
fi
docker run --rm --name l2-tests --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 60g \
    -v "$PWD/packages/spark_ds41:/src:ro" -v "$PWD/packages/spark_ds41/spark_ds41:$site:ro" "${over[@]}" -v "$PWD/cache/weights-in-the-l2:/w" \
    -e PYTHONDONTWRITEBYTECODE=1 -e TILELANG_CACHE_DIR=/w/tilelang -e HF_HUB_OFFLINE=1 -w /src --entrypoint python3 "$image" \
    -m pytest -q -p no:cacheprovider "${@/#/tests/}" > "$out" 2>&1
code=$?; grep -v "TileLang:" "$out" | tail -"${LINES_SHOWN:-15}"; exit $code
