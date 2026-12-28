#!/usr/bin/env bash
# layer_bench.py under nsys: bench_trace.sh OUTDIR ROUNDS NAME...   (versions that bench.sh unpacked into cache/sooner-arms)
set -uo pipefail
out=$(realpath -m "$1") rounds=$2; shift 2
cd "$(git rev-parse --show-toplevel)"; mkdir -p "$out"
here=experiments/2026-12-28-missing-experts-sooner nsys=/opt/nvidia/nsight-systems/2025.3.2
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
for name in "$@"; do
    docker run --rm --name sooner-bench --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
        --security-opt seccomp=unconfined --security-opt label=disable --memory 60g --memory-swap 60g \
        -v "$PWD/cache/sooner-arms/$name:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/$here:/b:ro" -v "$out:/out" \
        -v "${EXPERTS:?}:/experts:ro" -v "$PWD/cache/sooner-jit:/cache" -v "$nsys:/nsys:ro" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= \
        -e XDG_CACHE_HOME=/cache/xdg -e CUDA_DEVICE_MAX_CONNECTIONS=32 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 \
        -e SLOT_MEMORY=device ${EXTRA:-} --entrypoint /nsys/target-linux-sbsa-armv8/nsys "${IMAGE:-spark-ds41f:exp-candidate-91-r6}" \
        profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o "/out/$name" \
        python3 /b/layer_bench.py /experts "/out/$name.json" "$rounds" > "$out/$name.txt" 2>&1
    echo "$name: exit $?"; grep -E "^missing|outputs|Error" "$out/$name.txt"
    sudo -n chown -R "$(id -u):$(id -g)" "$out"
    nsys export --type sqlite --force-overwrite true -o "$out/$name.sqlite" "$out/$name.nsys-rep" > /dev/null 2>&1
done
