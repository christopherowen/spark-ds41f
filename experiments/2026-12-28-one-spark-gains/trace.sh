#!/usr/bin/env bash
# One boot in normal use with every access of the GPU to memory that CUDA did not allocate on record.
#   trace.sh NAME COMMIT SLOTS PROMPT_SLOTS GROUPS
# Results in ~/one-spark-gains/out/NAME: gpu-ranges.txt (gpu_ranges.bt: faults of the GPU on ordinary memory), host-copies.* (host_copies.c: copies from
# and to such memory with their Python lines), maps.txt and smaps.txt (the engine's memory at the end of the start and after the last request).
set -uo pipefail
name=$1 work=~/one-spark-gains here=$(cd "$(dirname "$0")" && pwd) image=spark-ds41f:exp-candidate-91-r12
export TRACE=$work/trace
rm -rf "$TRACE"; mkdir -p "$TRACE"; cp "$here/host_copies.c" "$TRACE/"
docker run --rm --network none -v "$TRACE":/trace --entrypoint bash $image -c 'cuda=$(dirname $(dirname $(command -v nvcc)))
gcc -shared -fPIC -O2 -I$cuda/include -I$(python3 -c "import sysconfig; print(sysconfig.get_path(\"include\"))") -o /trace/host_copies.so /trace/host_copies.c -ldl' < /dev/null || exit 1
sudo -n timeout 1700 bpftrace "$here/gpu_ranges.bt" > "$TRACE/gpu-ranges.txt" 2>&1 & tracer=$!
stop_tracer() { for p in $(pgrep -P $tracer) $(pgrep -P "$(pgrep -P $tracer | head -1)" 2> /dev/null); do sudo -n kill -INT "$p" 2> /dev/null; done; }
trap stop_tracer EXIT
(
    until [[ -s $work/out/$name/memory-start.txt || -e $work/out/$name/stop.txt ]]; do sleep 1; done
    while engine=$(pgrep -f '^VLLM::EngineCor' | head -1) && [[ $engine ]]; do
        sudo -n cat /proc/$engine/maps > "$TRACE/maps.part" 2> /dev/null && mv "$TRACE/maps.part" "$TRACE/maps.txt"
        sudo -n cat /proc/$engine/smaps > "$TRACE/smaps.part" 2> /dev/null && mv "$TRACE/smaps.part" "$TRACE/smaps.txt"
        sleep 20
    done
) &
"$here/node.sh" boot "$@"; code=$?
stop_tracer; trap - EXIT
wait
sudo -n chown -R "$USER" "$TRACE"; cp "$TRACE"/{gpu-ranges.txt,maps.txt,smaps.txt} "$TRACE"/host_copies.[0-9]* "$work/out/$name/" 2> /dev/null
echo "$(date -u +%T) $name TRACE DONE, exit $code" | tee -a $work/out/node.log
exit $code
