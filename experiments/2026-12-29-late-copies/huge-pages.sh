#!/usr/bin/env bash
# Does expert staging in huge pages (bf2cd6c9bce) act on this node? huge-pages.sh OUTFILE: about 2 minutes, no engine may run.
# reads.py of 2026-12-28-missing-experts-sooner with and without it, two runs each. No kernel reads the staging, only copies do.
set -uo pipefail
out=$(realpath -m "$1") change=bf2cd6c9bce from=origin/exp/2026-12-28-missing-experts-sooner
cd "$(git rev-parse --show-toplevel)"; mkdir -p "$(dirname "$out")" cache/unit-jit cache/pages
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
experts=$(ls -d ~/projects/spark-ds41f/cache/ds41_expert_slots/*/tp1-rank0 | head -1)
git cat-file -e "$change^{commit}" 2>/dev/null && git cat-file -e "$from^{commit}" 2>/dev/null ||
    git fetch -q origin exp/2026-12-28-staging-in-huge-pages exp/2026-12-28-missing-experts-sooner:refs/remotes/$from || exit 1
for arm in now=$change~1 huge=$change; do
    rm -rf "cache/pages/${arm%%=*}" && mkdir -p "cache/pages/${arm%%=*}"
    git archive "${arm#*=}:packages/spark_ds41/spark_ds41" | tar -x -C "cache/pages/${arm%%=*}" || exit 1
done
git show "$from:experiments/2026-12-28-missing-experts-sooner/reads.py" > cache/pages/reads.py || exit 1
sed -i '/^frames = /i print(*[line.strip() for line in open("/proc/self/smaps_rollup") if line.startswith("AnonHugePages")])' cache/pages/reads.py
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 105 * 1048576 )); do sleep 2; done
{
    echo "$(date -u +%FT%TZ) $(hostname), pages of $(getconf PAGESIZE) bytes, transparent huge pages: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    echo "us: the CPU's part of the call, W1/W3 in the slot, all in the slot: median (mean)"
    for arm in now huge huge now; do
        echo "== $arm"
        docker run --rm --name prompt-gaps-pages --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
            --memory 60g --memory-swap 60g -v "$PWD/cache/pages/$arm:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$PWD/cache/pages:/b:ro" -v "$experts:/experts:ro" \
            -v "$PWD/cache/unit-jit:/cache" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_PLUGINS= -e XDG_CACHE_HOME=/cache/xdg -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
            -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute -e OMP_NUM_THREADS=8 \
            --entrypoint python3 "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" /b/reads.py /experts 150 2>&1 | grep -vE "^\s*$" | tail -12
        echo "exit ${PIPESTATUS[0]}"
    done
} > "$out" 2>&1
grep -c "^exit 0" "$out" | sed "s/$/ of 4 runs ended well/"
