#!/usr/bin/env bash
# steps_trace.sh ADDRESS FOLDER   After the counted requests, in the container that run.sh started: which kernels a decode step runs, for the same steps in every build (steps_report.py compares two).
g=$(dirname "$(readlink -f "$0")"); w=$(readlink -f "$2/../.."); name=$(basename "$2"); kv=$w/builds/${name%-*}/kv; c=spark-ds41f-gap
pid=$(docker logs $c 2>&1 | grep -oE "EngineCore pid=[0-9]+" | tail -1 | cut -d= -f2); sudo -n rm -f $kv/steps*; sudo -n cp $g/steps_inside.py $kv/
docker exec --privileged $c python3 -c "import sys; sys.remote_exec($pid, '/cache/ds41_kv_nvme/steps_inside.py')"; echo "profiler inside the engine: exit $?"
timeout 300 python3 $g/steps_trace.py "$1" $w/prompts.json "$2" $kv
for n in copy prose; do [[ -e $kv/steps-$n.json ]] || continue; sudo -n mv $kv/steps-$n.json "$2/steps-$n-trace.json"; sudo -n chown $USER "$2/steps-$n-trace.json"; python3 $g/compact.py "$2/steps-$n-trace.json" "$2/steps-$n.tsv.gz" && rm "$2/steps-$n-trace.json"; done
sudo -n rm -f $kv/steps*
