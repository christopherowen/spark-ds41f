#!/usr/bin/env bash
# One boot on this node: arm.sh NAME COMMIT GROUPS OUTDIR
# Starts the engine with that commit's spark_ds41, runs client.py, keeps the log and stops the engine. Needs SONAR.
# MARKS=1: the GPU's waits in each chunk, and what is read ahead and used in each layer (slower, not for timing).
# DRIVE=256: so many of the slots are written by the drive itself (exp/2026-12-28-prompt-stack only).
# PATCH=FILE: another patch to this commit's spark_ds41.
# CHUNKS=1: chunks of 61,440 tokens while a prompt is alone (versions with 2026-12-28-two-chunks-a-layer only).
# FLAT=1: without the 96-row prompt kernels of 2026-12-28-tall-prompt-kernels.
set -uo pipefail
name=$1 version=$2 groups=$3; out=$(realpath -m "$4")/$1
cd "$(git rev-parse --show-toplevel)"
here=experiments/2026-12-28-prompt-gaps profile=$here/tp1.local.json engine=prompt-gaps
[[ -z $(docker ps -q) ]] || { echo "a container runs on this node"; exit 1; }
if [[ -n ${DRIVE:-} ]]; then
    jq --argjson drive "$DRIVE" '.set.expert_offload.drive_slots = $drive' $profile > $here/tp1-drive.local.json && profile=$here/tp1-drive.local.json || exit 1
fi
if [[ -n ${CHUNKS:-} ]]; then  # 21 slots pay for what the larger step budget always takes
    jq '.set.expert_offload.global_slots -= 21 | .set.expert_offload.long_chunk_memory_slots = 1205
        | .serve_options["--max-num-batched-tokens"] = "61488" | .serve_options["--long-prefill-token-threshold"] = "32768"' $profile > $here/tp1-chunks.local.json &&
        profile=$here/tp1-chunks.local.json || exit 1
fi
rm -rf cache/engine && mkdir -p "$out" cache/engine cache/kv
sudo -n rm -f cache/kv/kv_slots.bin # each boot starts without saved prompts
git archive "$version:packages/spark_ds41/spark_ds41" | tar -x -C cache/engine || exit 1
if [[ -n ${MARKS:-} ]]; then  # the second patch fits versions with this change
    marks=marks.patch; grep -q SPLIT_MIN_ROWS cache/engine/expert_slots/cache.py && marks=marks-gaps.patch
    patch -s -p1 -d cache/engine < "$here/$marks" || exit 1
fi
if [[ -n ${PATCH:-} ]]; then patch -s -p1 -d cache/engine < "$PATCH" || exit 1; fi
if [[ -n ${FLAT:-} ]]; then patch -s -R -p1 -d cache/engine < "$here/no-tall.patch" || exit 1; fi
until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
health() {  # the drive slows itself down when it gets hot
    echo "$1: $(sudo -n nvme smart-log /dev/nvme0n1 | awk -F: '/^temperature|Trans Count|Total Time/{gsub(/[ \t]+/, " "); printf "%s;", $0}') gpu $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
}
others() { echo "$1: $(ps -eo pid,etimes,pcpu,args | awk '$4 == "du" {print}' | xargs -d '\n' echo "du:") $(awk '/^(MemFree|Cached|MemAvailable)/{printf "%s %.1f GiB ", $1, $2 / 1048576}' /proc/meminfo)"; }
{ date -u +%FT%TZ; health before; others before; hostname; git rev-parse HEAD "$version"; echo "marks ${MARKS:-no} flat ${FLAT:-no} $(jq -c .set.expert_offload $profile)"; } > "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster start --apply --replace --change-shape > "$out/start.txt" 2>&1
code=$?
echo "start exit $code" | tee -a "$out/summary.txt"
if [[ $code == 0 ]]; then
    for file in expert_slots/cache.py tilelang/moe.py; do
        [[ $(docker exec $engine sha256sum /usr/local/lib/python3.14/dist-packages/spark_ds41/$file | cut -c1-64) == $(sha256sum cache/engine/$file | cut -c1-64) ]] ||
            { echo "the engine runs another $file" | tee -a "$out/summary.txt"; code=1; }
    done
fi
if [[ $code == 0 ]]; then
    PYTHONPATH=${SONAR:?} timeout 1500 python3 "$here/client.py" http://127.0.0.1:8000 "$out/client.json" "$groups" 2>&1 | tee "$out/client.txt"
fi
{ health after; others after; } >> "$out/summary.txt"
docker logs --timestamps $engine > "$out/engine.log" 2>&1
grep -E "\[prompt_(gpu|mem)\]" "$out/engine.log" | cut -c1-1600 > "$out/marks.txt"; [[ -s $out/marks.txt ]] || rm "$out/marks.txt"
grep -E "init engine|startup complete|memory_breakdown|global_slots|prompt_memory\]|stay without memory|KV cache size" "$out/engine.log" | cut -c1-420 | tail -16 >> "$out/summary.txt"
bin/spark --cluster-config "$profile" cluster stop --apply > "$out/stop.txt" 2>&1
echo "arm $name done, client $(tail -1 "$out/client.txt" 2>/dev/null)"
exit $code
