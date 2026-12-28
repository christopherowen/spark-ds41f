#!/usr/bin/env bash
# Kernel tests with both builds of every matrix-multiply kernel: tests.sh OUTDIR compare|time FILE...
# compare: several test processes at once, no timing (also fills the compile cache). time: one process, timing each case.
# PACKAGE: another spark_ds41 package than the checkout's (the base commit's, to time kernels that now have the directive).
# MMA_KNOWN, MMA_SERVED: files under ~/mma-throughput (see mma_pairs.py).
set -uo pipefail
export MMA_COMPARE=${MMA_COMPARE:-12} MMA_SHAPES=${MMA_SHAPES:-8}
out=$(realpath -m "$1") mode=$2; shift 2
cd "$(git rev-parse --show-toplevel)"
image=${IMAGE:-$(jq -r .set.container.image experiments/2026-12-27-candidate-91/tp1.json)}
cache=$HOME/mma-throughput/tilelang; mkdir -p "$out" "$cache"
run() {  # NAME FILE...
    local name; name=$(basename "$1" | sed 's/\.py//; s/[^A-Za-z0-9_.-]/-/g'); shift
    docker run --rm --name "mma-$name" --gpus all --ipc host --network none --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
        --memory 100g -w /w/packages/spark_ds41 -v "$PWD:/w:ro" -v "${PACKAGE:-$PWD/packages/spark_ds41/spark_ds41}:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
        -v "${PACKAGE:-$PWD/packages/spark_ds41/spark_ds41}:/w/packages/spark_ds41/spark_ds41:ro" \
        -v "$PWD/experiments/2026-12-28-mma-throughput/tools:/b:ro" -v "$cache:/c/tilelang" -v "$out:/out" \
        -e PYTHONPATH=/b:/opt/spark-ds41f/candidate/vllm -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/c/tilelang \
        -v "$HOME/mma-throughput:/mma:ro" ${MMA_KNOWN:+-e MMA_KNOWN=/mma/$MMA_KNOWN} ${MMA_SERVED:+-e MMA_SERVED=/mma/$MMA_SERVED} -e MMA_COMPARE -e MMA_SHAPES -e MMA_FIT -e MMA_NULL -e MMA_PAIRS -e MMA_BLOCKS -e MMA_CALLS -e ROWS \
        -e MMA_OUT="/out/$name" -e MMA_TIME="$([[ $mode == time ]] && echo 1 || echo 0)" \
        --entrypoint python3 "$image" -m pytest -q -x --maxfail=20 -p mma_pairs -p no:cacheprovider "$@" > "$out/$name.log" 2>&1
    echo "$name exit $? $(tail -1 "$out/$name.log" | cut -c1-200)"
}
if [[ $mode == compare ]]; then
    for f in "$@"; do
        while (( $(jobs -rp | wc -l) >= ${JOBS:-4} )); do wait -n; done
        run "$f" "$f" &
    done
    wait
else
    for f in "$@"; do run "$f" "$f"; done
fi
