#!/usr/bin/env bash
# after.sh ADDRESS FOLDER   As $W/after-NAME-N.sh: what a long prompt does with the drive, the GPU and the expert slots. After the counted requests, in the container that run.sh started.
g=$(dirname "$(readlink -f "$0")"); w=$(readlink -f "$2/../.."); name=$(basename "$2"); kv=$w/builds/${name%-*}/kv; c=spark-ds41f-gap
pid=$(docker logs $c 2>&1 | grep -oE "EngineCore pid=[0-9]+" | tail -1 | cut -d= -f2); sudo -n cp $g/slots_inside.py $kv/; sudo -n rm -f $kv/slots.jsonl
docker exec --privileged $c python3 -c "import sys; sys.remote_exec($pid, '/cache/ds41_kv_nvme/slots_inside.py')"; echo "inside the engine: exit $?"
timeout 300 python3 $g/prompt_probe.py "$1" $w/prompts.json "$2/prompt-probe.json"; sudo -n cat $kv/slots.jsonl > "$2/slots.jsonl"; python3 $g/slots_report.py "$2"
