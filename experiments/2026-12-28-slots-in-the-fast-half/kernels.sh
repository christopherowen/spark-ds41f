#!/usr/bin/env bash
# Step 1 on this node: gate.sh OUTDIR. No engine may run. EXPERTS: the directory of the prepared expert files.
set -uo pipefail
mkdir -p "$1"; out=$(realpath "$1"); cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-layer-experts-in-one-half tools=experiments/2026-12-27-page-kind-sort/tools
image=${IMAGE:-spark-ds41f:exp-candidate-91-r6} cache=${CACHE:-$HOME/projects/spark-ds41f/cache} experts=${EXPERTS:?}
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
gcc -O2 -pthread -o "$out/find_markers" $tools/find_markers.c || exit 1
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
prepare() { # free memory as after `cluster start`, on a node that has been in use
    sudo -n python3 $tools/sort_free_memory.py --order mixed
    python3 $tools/todays_cleanup.py | sudo -n sh
    sudo -n python3 - < spark_ds41f/free_memory.py
}
prepare > "$out/memory.txt" 2>&1
rm -f "$out/magic" "$out/marks"
docker run --rm --name expert-halves --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
    --security-opt label=disable --memory 114g --memory-swap 114g -v "$PWD/packages/spark_ds41/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" \
    -v "$PWD/$here:/b:ro" -v "$out:/out" -v "$experts:/experts:ro" -v "$cache:/cache" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6 -e TILELANG_CACHE_DIR=/cache/spark-ds41f/jit/tilelang \
    -e CUDA_CACHE_PATH=/cache/spark-ds41f/jit/nv-compute -e OMP_NUM_THREADS=8 -e CHECK=${CHECK:-} --entrypoint python3 "$image" /b/expert_halves.py /experts /out > "$out/log.txt" 2>&1 & run=$!
while kill -0 $run 2>/dev/null; do
    if [[ -e $out/magic ]]; then
        magic=$(cat "$out/magic"); rm -f "$out/magic"
        sudo -n "$out/find_markers" "$magic" > "$out/marks.new"; mv "$out/marks.new" "$out/marks"
    fi
    awk '/MemAvailable/{print $2}' /proc/meminfo >> "$out/available.txt"; sleep 0.5
done
wait $run; echo "exit $?" | tee -a "$out/log.txt"
echo "lowest memory available: $(sort -n "$out/available.txt" | head -1 | awk '{printf "%.1f GiB", $1/1048576}')" | tee -a "$out/log.txt"
rm -f "$out/available.txt" "$out/find_markers" "$out"/marks*
if [[ ${RATES:-1} == 1 ]]; then # the memory rate of the same node, one half against both
    work=$(mktemp -d); /usr/local/cuda/bin/nvcc -O3 -std=c++17 -o "$work/page_kind_classify" $tools/page_kind_classify.cu -lcuda && gcc -O2 -pthread -o "$work/find_markers" $tools/find_markers.c &&
        (cd "$work" && LOCATE=1 timeout -k 5 120 ./page_kind_classify 64 malloc 0 0 auto) 2>&1 | grep -E "==|changes|warps|rror" > "$out/rates.txt"
    rm -r "$work"
fi
nvidia-smi --query-gpu=clocks.sm,temperature.gpu,clocks_event_reasons.active --format=csv,noheader >> "$out/log.txt"
