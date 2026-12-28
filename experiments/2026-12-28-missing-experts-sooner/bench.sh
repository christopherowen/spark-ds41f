#!/usr/bin/env bash
# One-layer runs on this node: bench.sh OUTDIR ROUNDS TURNS NAME=COMMIT...   (COMMIT "here": the checkout as it is)
# A name like frames-cpu runs the version with that VARIANT of layer_bench.py; SCRIPT=reads.py
# in the environment runs that instead. Each turn runs every named version once, in changing order. No engine may run. EXPERTS: the directory of the prepared expert files.
set -uo pipefail
out=$(realpath -m "$1") rounds=$2 turns=$3; shift 3
cd "$(git rev-parse --show-toplevel)"; mkdir -p "$out" cache/sooner-jit cache/sooner-arms
here=experiments/2026-12-28-missing-experts-sooner experts=${EXPERTS:?}
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 100 * 1048576 )); do sleep 2; done
for arm in "$@"; do
    dir=$PWD/cache/sooner-arms/${arm%%=*}; rm -rf "$dir"; mkdir -p "$dir"
    if [[ ${arm#*=} == /* ]]; then cp -r "${arm#*=}/." "$dir"  # a changed copy, for tries that are not kept
    elif [[ ${arm#*=} == here ]]; then cp -r packages/spark_ds41/spark_ds41/. "$dir"
    else git archive "${arm#*=}:packages/spark_ds41/spark_ds41" | tar -x -C "$dir" || exit 1; fi
done
for ((turn = 1; turn <= turns; turn++)); do
    order=("$@"); ((turn % 2)) || order=($(printf '%s\n' "$@" | tac))
    for arm in "${order[@]}"; do
        name=${arm%%=*} variant=; [[ $name == *-* ]] && variant=${name#*-}
        docker run --rm --name sooner-bench --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
            --security-opt seccomp=unconfined --security-opt label=disable --memory 60g --memory-swap 60g \
            -v "$PWD/cache/sooner-arms/$name:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/$here:/b:ro" -v "$out:/out" \
            -v "$experts:/experts:ro" -v "$PWD/cache/sooner-jit:/cache" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= \
            -e XDG_CACHE_HOME=/cache/xdg -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 \
            -e SLOT_MEMORY="${SLOT_MEMORY:-device}" -e VARIANT="$variant" ${EXTRA:-} \
            --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" $([[ ${SCRIPT:-} ]] && echo "/b/$SCRIPT /experts" || echo "/b/layer_bench.py /experts /out/$name-$turn.json") "$rounds" > "$out/$name-$turn.txt" 2>&1
        echo "$name turn $turn: exit $?"; grep -E "missing|registered|outputs|Error" "$out/$name-$turn.txt"
    done
done
