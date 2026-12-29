#!/usr/bin/env bash
# kernels.sh ADDRESS FOLDER   One more prompt of 120,000 tokens in the container that run.sh started, after the counted requests: which kernels take the GPU's time, pass by pass.
# It needs about 4 GiB of free memory: writing the trace took the node from 4.2 to 1.0 GiB (line2-1). So it is not part of after.sh; call it from $W/after-NAME-N.sh where there is room.
g=$(dirname "$(readlink -f "$0")"); w=$(readlink -f "$2/../.."); name=$(basename "$2"); kv=$w/builds/${name%-*}/kv; c=spark-ds41f-gap
(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 4 * 1048576 )) || { echo "less than 4 GiB free: no trace"; exit 1; }
pid=$(docker logs $c 2>&1 | grep -oE "EngineCore pid=[0-9]+" | tail -1 | cut -d= -f2)
sudo -n rm -f $kv/kernels*; sudo -n cp $g/kernels_inside.py $kv/; docker exec --privileged $c python3 -c "import sys; sys.remote_exec($pid, '/cache/ds41_kv_nvme/kernels_inside.py')"; echo "profiler inside the engine: exit $?"
# The engine runs it only when it wakes up, so a short request follows.
model=$(curl -s -m 20 "$1/v1/models" | jq -r '.data[0].id'); curl -s -m 60 "$1/v1/chat/completions" -H "Content-Type: application/json" -d "{\"model\": \"$model\", \"messages\": [{\"role\": \"user\", \"content\": \"Say hello.\"}], \"max_tokens\": 4, \"temperature\": 0}" > /dev/null
for _ in $(seq 60); do [[ -e $kv/kernels.on || -e $kv/kernels.done ]] && break; sleep 0.5; done
[[ -e $kv/kernels.on && ! -e $kv/kernels.done ]] && timeout 200 python3 $g/prompt_probe.py "$1" $w/prompts.json "$2/kernels-probe.json" -2; sudo -n touch $kv/kernels.off
for _ in $(seq 180); do [[ -e $kv/kernels.done ]] && break; sleep 1; done; sudo -n cat $kv/kernels.done
for f in kernels-trace.json kernels-layers.jsonl; do sudo -n mv $kv/$f "$2/$f"; done; sudo -n chown $USER "$2"/kernels-*; python3 $g/kernels_report.py "$2" 45
