#!/usr/bin/env bash
# One boot of one Spark with both repairs, for reference.py. About 27 minutes: up to 4 for the start, 23 for the questions.
#   one-boot.sh DIRECTORY TURNS.json     runs in a checkout of its own at ~/prompt-against-decode/one-boot, and only while the holder in ~/spark-hold.json names
# "prompt-against-decode" and no container runs. It touches no container but its own and does not write the hold.
set -uo pipefail
here=experiments/2026-12-29-prompt-against-decode name=spark-ds41f-turns work=~/prompt-against-decode main=~/projects/spark-ds41f
out=$(realpath -m "${1:?DIRECTORY}") turns=$(realpath "${2:?TURNS.json}"); mkdir -p "$out" $work/kv; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/one-boot.txt"; }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"prompt-against-decode"* ]] || { say "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s')"
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
    "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
sudo -n rm -rf $work/arm $work/kv/kv_slots.bin; mkdir -p $work/arm; git archive HEAD:packages/spark_ds41 | tar -x -C $work/arm || exit 1
spark() { bin/spark --cluster-config $here/one-boot.json "$@"; }
for n in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
    spark cluster start --apply --replace --change-shape --unqualified-shape > "$out/start-$n.txt" 2>&1 && break
    docker logs --timestamps $name > "$out/engine-start-$n.log" 2>&1
    say "start $n failed: $(grep -m1 "ERROR\|FAIL" "$out/start-$n.txt" | cut -c1-300)"; [[ $n == 1 ]] || exit 1
done
say "ready"; free=$out/free-memory.txt; (while sleep 5; do awk -v t="$(date -u +%T)" '/MemAvailable/{printf "%s %.2f GiB\n", t, $2 / 1048576}' /proc/meminfo; done > "$free") & sampler=$!
timeout 1560 python3 $here/reference.py http://127.0.0.1:8000 $work/arm/spark_ds41 "$turns" "$out/reference.json" 23 > "$out/reference.txt" 2>&1; say "reference.py: exit $?"
kill $sampler
docker logs --timestamps $name > "$out/engine.log" 2>&1; say "the engine still runs: $(docker ps -q --filter name=$name | wc -l)"
sleep 5; for unit in $(systemctl list-units --all --plain --no-legend '*memguard*' | awk '{print $1}'); do journalctl -u "$unit" --since "-40 min" --no-pager; done > "$out/guard.txt" 2>&1  # before the stop, which ends the guard
spark cluster stop --apply > "$out/stop.txt" 2>&1; docker rm $name > /dev/null 2>&1; sudo -n rm -rf $work/kv
python3 $here/reference.py compare "$out/reference.json" | tee "$out/compare.txt"
say "DONE"
