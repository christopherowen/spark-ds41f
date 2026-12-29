#!/usr/bin/env bash
# file_pages.py (for programs-copies: program_reads.py) in the image, one container an arm: file_pages.sh OUT.txt SPARK_DS41_DIR ARM:SECONDS...
# If a wait lasts over a second, the page faults are counted for a second by process, address and result, with the way into the kernel.
set -uo pipefail
out=$(realpath -m "$1") package=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd); work=~/one-spark-gains; mkdir -p "$(dirname "$out")" $work/jit
root=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/ | head -1)
[[ $root ]] || { echo "no snapshot"; exit 2; }
root=/hub/$(realpath --relative-to="$HOME/.cache/huggingface/hub" -s "$root")
count='kprobe:handle_mm_fault { @[comm] = count(); @from[comm, kstack(7)] = count(); @page[comm, arg1] = count(); }
kretprobe:handle_mm_fault { @returned[comm, retval] = count(); }
interval:s:1 { print(@); print(@from, 6); print(@page, 12); print(@returned, 8); clear(@); clear(@from); clear(@page); clear(@returned); exit(); }'
for arm in "$@"; do
    limit=100g; [[ $arm == *-short:* || $arm == *-locked:* ]] && limit=4g
    log=$out.${arm%:*} script=file_pages.py; [[ $arm == programs-* ]] && script=program_reads.py
    docker run --rm --name one-spark-gains-pages --gpus all --network none --ipc host --cap-add IPC_LOCK --ulimit memlock=-1:-1 --security-opt seccomp=unconfined \
        --memory $limit --memory-swap $limit -v "$package:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro" -v "$here:/t:ro" -v "$work/jit:/cache" \
        -v "$HOME/.cache/huggingface/hub:/hub:ro" -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e TILELANG_CACHE_DIR=/cache/tilelang -e CUDA_CACHE_PATH=/cache/nv-compute \
        -e XDG_CACHE_HOME=/cache/xdg -e OMP_NUM_THREADS=4 --entrypoint timeout "${IMAGE:-spark-ds41f:exp-candidate-91-r12}" $(( ${arm#*:} + 180 )) \
        python3 "/t/$script" "${arm%:*}" "${arm#*:}" "$root" > "$log" 2>&1 &
    seen=0
    while kill -0 $! 2> /dev/null; do
        if (( seen < 3 && $(grep -c "HANG" "$log" 2> /dev/null || true) > seen )); then
            (( seen++ )); sudo -n timeout 20 bpftrace -e "$count" > "$log.faults-$seen" 2>&1
        fi
        sleep 0.2
    done
    wait $!; echo "exit $? $arm" >> "$log"
    grep -vE "^\s*$|Warning|warn" "$log" | tail -25 | tee -a "$out"
done
