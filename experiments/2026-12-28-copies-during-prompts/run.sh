#!/usr/bin/env bash
# The probes in the engine's image, without an engine, about two minutes: run.sh OUTFILE [PROBE...]   (copy_queue copy_rate)
set -uo pipefail
out=$(realpath -m "$1"); shift; cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")"
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( $# )) || set -- copy_rate copy_queue
docker run --rm --name copy-probes --gpus all --network none --ipc host --ulimit memlock=-1:-1 --memory 16g \
    -v "$PWD/experiments/2026-12-28-copies-during-prompts:/e:ro" --entrypoint bash spark-ds41f:exp-candidate-91-r6 -c '
    for probe; do echo "== $probe"; nvcc -O3 -std=c++17 -arch=native "/e/$probe.cu" -o "/tmp/$probe" && "/tmp/$probe"; done' probes "$@" > "$out" 2>&1
echo "exit $?" | tee -a "$out"; cat "$out"
