#!/usr/bin/env bash
# record.sh ADDRESS FOLDER [CONTAINER]   Behind the counted requests of a start that runs anyway, on its node: notes in the engine which experts a step evicts that are read again soon,
# for eight new questions with code, two pairs of copies and four copies. About three minutes; writes FOLDER/hold-evictions.{tsv,json,txt}. It changes nothing in the engine and stops nothing.
set -uo pipefail; g=$(dirname "$(readlink -f "$0")"); c=${3:-spark-ds41f-gap}; mkdir -p "$2"
kv=$(docker inspect "$c" --format '{{range .Mounts}}{{if eq .Destination "/cache/ds41_kv_nvme"}}{{.Source}}{{end}}{{end}}'); [[ -d $kv ]] || { echo "no folder of $c for /cache/ds41_kv_nvme"; exit 1; }
pid=$(docker logs "$c" 2>&1 | grep -oE "EngineCore pid=[0-9]+" | tail -1 | cut -d= -f2); [[ $pid ]] || { echo "no engine in $c"; exit 1; }
sudo -n rm -f "$kv"/evictions*; sudo -n cp "$g/inside.py" "$kv/evictions_inside.py"
docker exec --privileged "$c" python3 -c "import sys; sys.remote_exec($pid, '/cache/ds41_kv_nvme/evictions_inside.py')"; echo "recorder inside the engine: exit $?"
timeout 390 python3 "$g/client.py" "$1" "$2/hold-evictions.json"; echo "recorder: $(sudo -n cat "$kv/evictions.ready" 2>&1 | tail -3)"
sudo -n touch "$kv/evictions.stop"; for _ in $(seq 60); do sudo -n test -e "$kv/evictions.tsv" && break; sleep 0.5; done
sudo -n cat "$kv/evictions.tsv" > "$2/hold-evictions.tsv" && python3 "$g/report.py" "$2" | tee "$2/hold-evictions.txt"; sudo -n rm -f "$kv"/evictions*
