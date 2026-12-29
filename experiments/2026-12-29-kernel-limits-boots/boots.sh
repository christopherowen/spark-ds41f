#!/usr/bin/env bash
# boots.sh OUT WITH WITHOUT [END]   Two starts of one Spark on this node with the same profile, client and prompts: first the package of commit WITH, then that of WITHOUT.
# END (HHMM, UTC, default 0310): the client is cut off then. Runs only while the holder in ~/spark-hold.json names "kernel-limits" and no container runs; it touches no container but
# its own and does not write the hold. From first-boot.sh of 2026-12-29-proven-for-candidate-91. Needs the r12 image, one Spark's packed Engram files and 30 GiB of free disk.
set -uo pipefail
here=experiments/2026-12-29-kernel-limits-boots name=spark-ds41f-limits work=~/kernel-limits-boots main=~/projects/spark-ds41f url=http://127.0.0.1:8000
out=$(realpath -m "${1:?OUT}") with=${2:?WITH} without=${3:?WITHOUT} end=${4:-0310}; mkdir -p "$out" $work; cd "$(dirname "$0")/../.." || exit 1
say() { echo "$(date -u +%T) $*" | tee -a "$out/boots.txt"; }
left() { echo $(( $(date -u -d "${end:0:2}:${end:2:2}" +%s) - $(date +%s) )); }
drive() { sudo -n nvme smart-log /dev/nvme0n1 2> /dev/null | grep -iE "^temperature|T1 Trans" | xargs; }
[[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"kernel-limits"* ]] || { say "the hold of this node does not name this work"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs: $(docker ps --format '{{.Names}}' | xargs)"; exit 1; }
ls $main/cache/spark-ds41f/engram-*/*-tp1-rank0-*.packed > /dev/null || { say "one Spark's Engram files are missing"; exit 1; }
[[ -s $work/prompts.json ]] || { say "no prompts"; exit 1; }
say "$(hostname), $(uname -r), $(git log -1 --format='%h %s'), $(df --output=avail -BG ~ | tail -1 | xargs) of disk free, drive $(drive)"
ip=$(jq -r --arg n "$(hostname)" '.nodes[] | select(.name == $n) | .management_ip' $main/config/nodes.json)
printf '{"schema_version": 1, "ssh_user": "%s", "nodes": [{"name": "%s", "rank": 0, "management_ip": "%s", "head": true}]}\n' \
    "$USER" "$(hostname)" "${ip:?this node is not in config/nodes.json}" > config/nodes-tp1.local.json
spark() { bin/spark --cluster-config $here/boot.json "$@"; }

arm() {  # arm NAME COMMIT MINUTES: one start, the client for MINUTES at most, one stop
    local n dir=$out/$1 seconds; mkdir -p "$dir"; sudo -n rm -rf $work/arm $work/kv; mkdir -p $work/arm $work/kv
    git archive "$2:packages/spark_ds41" | tar -x -C $work/arm || return 1
    for n in 1 2; do  # the first start of new kernels compiles them beside the loaded model, and the memory guard may stop it
        until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 1; done
        spark cluster start --apply --replace --change-shape --unqualified-shape > "$dir/start-$n.txt" 2>&1 && break
        docker logs --timestamps $name > "$dir/engine-start-$n.log" 2>&1
        say "$1: start $n failed: $(grep -m1 "ERROR\|FAIL\|refuse" "$dir/start-$n.txt" | cut -c1-400)"; [[ $n == 1 ]] || return 1
    done
    say "$1 ($2) ready after $n start(s), free $(awk '/MemAvailable/{printf "%.2f GiB", $2 / 1048576}' /proc/meminfo), drive $(drive)"
    seconds=$(( $(left) - 40 )); (( seconds < $3 * 60 )) || seconds=$(( $3 * 60 ))
    timeout $seconds python3 $here/client.py $url $work/prompts.json "$dir/client.json" all > "$dir/client.txt" 2>&1; say "$1: client exit $?: $(tail -1 "$dir/client.txt")"
    docker logs --timestamps $name > "$dir/engine.log" 2>&1; spark cluster stop --apply > "$dir/stop.txt" 2>&1; docker rm $name > /dev/null 2>&1
    say "$1: stopped, errors in the log $(grep -cE ' ERROR |Traceback' "$dir/engine.log"), drive $(drive)"
}
(while sleep 0.5; do echo "$(date -u +%T) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$out/available.txt") & sampler=$!
trap 'kill $sampler 2> /dev/null' EXIT
arm with "$with" 17
if (( $(left) > 420 )); then arm without "$without" 17; else say "no time for the boot without"; fi
say "lowest memory available $(sort -n -k2 "$out/available.txt" | head -1 | awk '{printf "%.2f GiB at %s", $2 / 1048576, $1}')"
sudo -n rm -rf $work/kv $work/arm; say DONE
