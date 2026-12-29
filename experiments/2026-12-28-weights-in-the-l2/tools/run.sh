#!/usr/bin/env bash
# A script of this directory in the engine's image, without an engine: run.sh OUTDIR SCRIPT.py [ARGUMENT ...]   (OUTDIR/SCRIPT.json, .txt)
# TRACED=1 runs it under nsys, whose trace is not kept: it shows what the tracer changes.
set -uo pipefail
mkdir -p "$1"; out=$(realpath "$1") script=$2; shift 2; cd "$(git rev-parse --show-toplevel)"
here=$PWD/experiments/2026-12-28-weights-in-the-l2/tools image=${IMAGE:-spark-ds41f:exp-candidate-91-r12}
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
mkdir -p cache/weights-in-the-l2/tilelang
# The prefetch as it was at the base commit, for prefetch_pace.py.
git show 3110838d417:packages/spark_ds41/spark_ds41/tilelang/l2_prefetch_kernel.py > cache/weights-in-the-l2/l2_prefetch_kernel_before.py || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 60 * 1048576 )); do sleep 2; done
under=() ; [[ ${TRACED:-} ]] && under=(-v /opt/nvidia/nsight-systems/2025.3.2:/nsys:ro -e "UNDER=/nsys/target-linux-sbsa-armv8/nsys profile --trace=cuda --sample=none --cpuctxsw=none -o /tmp/trace")
docker run --rm --name l2-probe "${under[@]}" --gpus all --network none --ipc host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --memory 60g \
    -v "$here:/b:ro" -v "$out:/out" -v "$PWD/cache/weights-in-the-l2:/w" -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -e PYTHONDONTWRITEBYTECODE=1 -e TILELANG_CACHE_DIR=/w/tilelang -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 --entrypoint bash "$image" -c '
    [[ /w/libl2probe.so -nt /b/l2_probe.cu ]] || nvcc -O3 -std=c++17 -arch=sm_121 -shared -Xcompiler -fPIC -o /w/libl2probe.so /b/l2_probe.cu || exit 1
    script=$1; shift; exec ${UNDER:-} python3 "/b/$script" "/out/${script%.py}.json" "$@"' run "$script" "$@" > "$out/${script%.py}.txt" 2>&1
code=$?
nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active,driver_version --format=csv,noheader >> "$out/${script%.py}.txt"
tail -${LINES_SHOWN:-15} "$out/${script%.py}.txt"; exit $code
