#!/usr/bin/env bash
# kernel_cost.sh OUTFILE STEP...: kernel_cost.py with the spark_ds41 of each step (steps.txt). No engine may run.
out=$(realpath "$1"); shift; cd "$(git rev-parse --show-toplevel)"; here=experiments/2026-12-28-send-guesses-well; mkdir -p cache/send-guesses-jit
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
for step in "$@"; do
    source=$(awk -v s="$step" '$1 == s {print $2}' $here/steps.txt); rm -rf cache/send-guesses-cost; mkdir -p cache/send-guesses-cost/spark_ds41
    git archive "$source:packages/spark_ds41/spark_ds41" | tar -x -C cache/send-guesses-cost/spark_ds41
    for rows in 1 4; do
        echo "step $step ($source)"; docker run --rm --name send-guesses-unit --gpus all --network none -v "$PWD/cache/send-guesses-cost/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
            -v "$PWD/$here:/h:ro" -v "$PWD/cache/send-guesses-jit:/cache" -e PYTHONDONTWRITEBYTECODE=1 -e TILELANG_CACHE_DIR=/cache/tilelang --entrypoint python3 spark-ds41f:exp-candidate-91-r6 /h/kernel_cost.py $rows 2>&1 | grep -v Warning
    done
done > "$out" 2>&1
