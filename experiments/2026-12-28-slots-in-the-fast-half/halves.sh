#!/usr/bin/env bash
# Memory timings on this node, no engine: halves.sh OUT.txt [GiB] [handle MiB ...]
set -uo pipefail
out=$(realpath "$1"); gib=${2:-96}; shift 2; cd "$(git rev-parse --show-toplevel)"
here=$PWD/experiments/2026-12-28-slots-in-the-fast-half tools=$PWD/experiments/2026-12-27-page-kind-sort/tools
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
(( gib <= 96 )) || { echo "at most 96 GiB"; exit 1; }
work=$(mktemp -d); trap 'rm -r "$work"' EXIT
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -o "$work/halves_probe" "$here/halves_probe.cu" -lcuda && gcc -O2 -pthread -o "$work/find_markers" "$tools/find_markers.c" || exit 1
for mib in "$@"; do
    if [[ ${PREPARE:-1} == 1 ]]; then  # free memory as after `cluster start`, on a node that has been in use
        sudo -n python3 "$tools/sort_free_memory.py" --order mixed
        python3 "$tools/todays_cleanup.py" | sudo -n sh
        sudo -n python3 - < spark_ds41f/free_memory.py
    fi
    (cd "$work" && timeout -k 5 300 python3 "$here/guard.py" $((gib + 4)) 10 -- ./halves_probe "$gib" "$mib")
    nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader
done > "$out" 2>&1
cat "$out"
