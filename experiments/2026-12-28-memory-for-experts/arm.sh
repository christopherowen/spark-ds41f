#!/usr/bin/env bash
# One boot on this node: arm.sh NAME PROFILE GROUPS OUTDIR   (PROFILE: base, change, slots, heap, heap-change;
# with 64 KiB pages, started by node.sh: base-64k, change-64k, slots-64k.local, and IMAGE=spark-ds41f:exp-candidate-91-r10)
# Starts the engine, records its memory by owner, runs client.py, records the memory again,
# keeps the log and stops the engine. With HEAP=1 it also lists what the large areas hold.
set -uo pipefail
name=$1 groups=$3 out=$4/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-memory-for-experts
profile=$here/$2.json
mkdir -p "$out" cache/memory-kv
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
heat() { sudo -n nvme smart-log /dev/nvme0 2>/dev/null | grep -E "^temperature|Thermal Management" | tr -s ' \t' ' ' | xargs -d '\n' echo "drive $1:"; }
sudo -n rm -f cache/memory-kv/kv_slots.bin
BASE=3110838d417  # candidate-91 r10, without the change
IMAGE=${IMAGE:-spark-ds41f:exp-candidate-91-r6}  # the profile's
rm -rf cache/memory && mkdir -p cache/memory/base
git archive "$BASE:packages/spark_ds41/spark_ds41" | tar -x -C cache/memory/base || exit 1
# The image's vLLM files that the change patches.
mkdir -p cache/memory/vllm
docker run --rm --network none --entrypoint tar "$IMAGE" -C /opt/spark-ds41f/candidate/vllm \
    -c vllm/tokenizers tests/tokenizers_ | tar -x -C cache/memory/vllm || exit 1
for change in "$here"/vllm/*.patch; do patch -s -p1 -d cache/memory/vllm < "$change" || exit 1; done
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
{ date -u +%FT%TZ; git rev-parse HEAD; echo "profile $2"; grep MemAvailable /proc/meminfo; heat before; } > "$out/summary.txt"
started=$(date +%s)
( while sleep 0.5; do echo "$(date +%s) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$out/available.txt" ) & sampler=$!
trap 'kill $sampler 2>/dev/null' EXIT
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape --unqualified-shape > "$out/start.txt" 2>&1
code=$?
ready=$(date +%s)
echo "start exit $code after $(( ready - started )) s" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    sudo -n python3 "$here/breakdown.py" > "$out/memory-start.txt" 2>&1
    python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
    sudo -n python3 "$here/breakdown.py" > "$out/memory-end.txt" 2>&1
    if [[ ${HEAP:-0} == 1 ]]; then
        sudo -n touch cache/memory/list-tensors; sleep 45
        sudo -n sh -c "cat cache/memory/tensors-*.txt" > "$out/tensors.txt"
        for process in VLLM::EngineCore "vllm serve"; do
            sudo -n python3 "$here/areas.py" "$(pgrep -of "$process")" > "$out/areas-${process//[^A-Za-z]/}.txt" 2>&1
            sudo -n python3 "$here/heap.py" "$(pgrep -of "$process")" 20 > "$out/heap-${process//[^A-Za-z]/}.txt" 2>&1
        done
    fi
fi
awk -v r="$ready" '{ k = $1 < r ? "starting" : "serving"; if (!(k in m) || $2 < m[k]) m[k] = $2 } END { for (k in m) printf "lowest MemAvailable while %s: %.2f GiB\n", k, m[k] / 1048576 }' "$out/available.txt" | tee -a "$out/summary.txt"
heat after >> "$out/summary.txt"
docker logs --timestamps spark-ds41f > "$out/engine.log" 2>&1
grep -E "Graph capturing|init engine|startup complete|memory_breakdown|global_slots" "$out/engine.log" | cut -c1-600 | tail -12 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
