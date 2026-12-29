#!/usr/bin/env bash
# boots.sh OUT PROVEN LIMITS [END]   One Spark on this node, two packages with the same profile, clients and prompts:
#   proven    the package of commit PROVEN: next turns, recorded answers and speeds, first tokens; then the same engine started again with its saved conversations
#   limits    the package of commit LIMITS: the same without the second start
# END (HHMM, UTC, default 0310): the clients are cut off then. Runs only while the holder in ~/spark-hold.json names "kernel-limits" and no container runs; it touches no container but
# its own and does not write the hold. From first-boot.sh of 2026-12-29-proven-for-candidate-91. Needs the r12 image, one Spark's packed Engram files and 30 GiB of free disk.
# Before, in ~/kernel-limits-boots: docs-src (the docs at 917ff6c7bd0), prompts.json (prompts.py), old/client.py and old/same.py, recorded-2.json and recorded-3.json (all four at 46cc49111f1).
set -uo pipefail
here=experiments/2026-12-29-kernel-limits-boots name=spark-ds41f-limits work=~/kernel-limits-boots main=~/projects/spark-ds41f url=http://127.0.0.1:8000
out=$(realpath -m "${1:?OUT}") proven=${2:?PROVEN} limits=${3:?LIMITS} end=${4:-0310}; mkdir -p "$out" $work; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/boots.txt"; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
free() { awk '/MemAvailable/{printf "%.2f GiB", $2 / 1048576}' /proc/meminfo; }
low() { awk -v a="$1" '$1 >= a && (!m || $2 < m) { m = $2; at = $1 } END { printf "%.2f GiB at %s", m / 1048576, at }' "$out/available.txt"; }  # since a time
drive() { sudo -n nvme smart-log /dev/nvme0n1 2> /dev/null | grep -iE "^temperature|T1 Trans" | xargs; }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"kernel-limits"* ]] || { say "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null || { say "one Spark's Engram files are missing"; exit 1; }
for f in prompts.json recorded-2.json recorded-3.json old/client.py old/same.py docs-src/docs; do [[ -s $work/$f ]] || { say "$work/$f is missing"; exit 1; }; done
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s'), $(df --output=avail -BG ~ | tail -1 | xargs) of disk free, drive $(drive)"
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
    "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
spark() { bin/spark --cluster-config $here/boot.json "$@"; }

start() {  # start NAME: with the package in $work/arm
    local n dir=$out/$1 began=$SECONDS at; mkdir -p "$dir"
    for n in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 1; done
        at=$(date -u +%T); spark cluster start --apply --replace --change-shape --unqualified-shape > "$dir/start-$n.txt" 2>&1 && break
        docker logs --timestamps $name > "$dir/engine-start-$n.log" 2>&1
        say "$1: start $n failed, lowest memory $(low "$at"): $(grep -m1 "ERROR\|FAIL\|refuse" "$dir/start-$n.txt" | cut -c1-400)"; [[ $n == 1 ]] || return 1
    done
    say "$1 ready after $n start(s), $((SECONDS - began)) s, lowest memory in this start $(low "$at"), free now $(free). $(grep -h -m1 '^ *code:' "$dir"/start-*.txt | tail -1 | xargs)"
    date -u +%T > "$dir/ready.txt"
}
stop() {  # stop NAME
    local dir=$out/$1 unit
    docker logs --timestamps $name > "$dir/engine.log" 2>&1; say "$1: the engine still runs: $(docker ps -q --filter "name=^$name\$" | wc -l), lowest memory while serving $(low "$(cat "$dir/ready.txt")")"
    for unit in $(systemctl list-units --all --plain --no-legend '*memguard*' | awk '{print $1}'); do journalctl -u "$unit" --since "-45 min" --no-pager; done > "$dir/guard.txt" 2>&1  # before the stop, which ends the guard
    spark cluster stop --apply > "$dir/stop.txt" 2>&1; docker rm $name > /dev/null 2>&1
    say "$1: slots without memory $(grep -c 'stay without memory' "$dir/engine.log"), io_uring_submit failed $(grep -c 'io_uring_submit failed' "$dir/engine.log"), errors $(grep -cE ' ERROR |Traceback' "$dir/engine.log"), drive $(drive)"
}
package() { sudo -n rm -rf $work/arm $work/kv; mkdir -p $work/arm $work/kv; git archive "$1:packages/spark_ds41" | tar -x -C $work/arm || return 1; say "package of $(git log -1 --format='%h %s' "$1")"; }
turns() { timeout 300 python3 $here/next_turns.py "${@:2}" > "$out/$1/next-turns.txt" 2>&1; say "$1: next turns, exit $?"; sed 's/^/    /' "$out/$1/next-turns.txt" | tee -a "$out/boots.txt"; }
seconds() { echo $(( $(left) - 40 < $1 ? $(left) - 40 : $1 )); }
speeds() {  # speeds NAME: the recorded prompts, one and four requests
    ( cd $work/docs-src && timeout "$(seconds 600)" python3 $work/old/client.py $url "$out/$1/speeds.json" straight,four ) > "$out/$1/speeds.txt" 2>&1; say "$1: one and four requests, exit $?"
    say "$1: answers against the recorded ones: $(python3 $work/old/same.py $work/recorded-2.json "$out/$1/speeds.json")"
    python3 $here/speeds.py $work/recorded-{2,3}.json "$out"/{proven,limits}/speeds.json 2> /dev/null | sed 's/^/    /' | tee -a "$out/boots.txt" || true
}
client() { timeout "$(seconds 780)" python3 $here/client.py $url $work/prompts.json "$out/$1/client.json" all > "$out/$1/client.txt" 2>&1; say "$1: first tokens, exit $?: $(tail -1 "$out/$1/client.txt" | cut -c1-200)"; }

(while sleep 0.5; do echo "$(date -u +%T) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$out/available.txt") & sampler=$!
trap 'kill $sampler 2> /dev/null' EXIT
package "$proven" || exit 1
if start proven; then
    turns proven first $url $work/docs-src "$out/saved.json"; speeds proven; client proven; sleep 3; stop proven
    if start proven-again; then turns proven-again restarted $url "$out/saved.json"; stop proven-again; fi
fi
say "PROVEN DONE"
if (( $(left) > 480 )); then
    package "$limits" && start limits && { turns limits first $url $work/docs-src "$out/saved-limits.json"; speeds limits; client limits; stop limits; }
else say "no time for the build with the kernel limits"; fi
say "lowest memory available $(sort -n -k2 "$out/available.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}')"
sudo -n rm -rf $work/kv $work/arm; say DONE
