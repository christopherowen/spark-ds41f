#!/usr/bin/env bash
# read_write_halves.sh OUTDIR HOLDER: compile and run read_write_halves.cu in the image, twice, about 2 minutes. Needs 45 GiB of free memory
# and no engine. Changes no setting of the node and needs no root: the halves are told apart by timing.
set -uo pipefail
out=$(realpath -m "$1") holder=$2 image=${IMAGE:-spark-ds41f:exp-candidate-91-r12} here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || { echo "the hold does not name $holder"; exit 1; }
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
for run in 1 2; do
    timeout 300 docker run --rm --name read-write-halves --pull=never --network=none --gpus all --memory=8g --memory-swap=8g -v "$here:/exp:ro" --entrypoint bash "$image" -c \
        'nvcc -O3 -std=c++17 -o /tmp/halves /exp/read_write_halves.cu -lcuda && /tmp/halves 32 malloc 0 64 8' 2>&1 | tee "$out/$(hostname -s)-$run.txt"
done
