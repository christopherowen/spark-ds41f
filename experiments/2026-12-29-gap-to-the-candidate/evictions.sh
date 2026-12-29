#!/usr/bin/env bash
# evictions.sh ADDRESS FOLDER   After the counted requests, in the container that run.sh started: eight requests with code and eight with prose once more, with evictions_inside.py in the engine. About three minutes.
g=$(dirname "$(readlink -f "$0")"); w=$(readlink -f "$2/../.."); name=$(basename "$2"); kv=$w/builds/${name%-*}/kv; c=spark-ds41f-gap
pid=$(docker logs $c 2>&1 | grep -oE "EngineCore pid=[0-9]+" | tail -1 | cut -d= -f2); sudo -n rm -f $kv/evictions*; sudo -n cp $g/evictions_inside.py $kv/
docker exec --privileged $c python3 -c "import sys; sys.remote_exec($pid, '/cache/ds41_kv_nvme/evictions_inside.py')"; echo "recorder inside the engine: exit $?"
timeout 300 python3 $g/client.py "$1" $w/prompts.json "$2/evictions-client.json" eight; echo "recorder: $(sudo -n cat $kv/evictions.ready 2>&1 | tail -3)"
sudo -n touch $kv/evictions.stop; for _ in $(seq 60); do sudo -n test -e $kv/evictions.tsv && break; sleep 0.5; done
sudo -n cat $kv/evictions.tsv > "$2/evictions.tsv" && python3 $g/evictions_report.py "$2"; sudo -n rm -f $kv/evictions*
