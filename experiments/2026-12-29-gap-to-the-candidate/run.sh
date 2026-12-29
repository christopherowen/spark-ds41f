#!/usr/bin/env bash
# run.sh NAME-N...   NAME-pN: few groups only (client.py parts), to tell which change does it; compare such starts only with each other. One timed start each, in the order given, of builds that build.sh set up. NAME-0 is a first start without requests, needed once after kernels changed: the engine compiles
# them all before it is ready.
# Each arm: waits for 110 GiB of free memory and for the drive to be within 3 C of the first arm (four minutes at most), starts, sends the client's requests, stops, and keeps
# everything in out/NAME-N. An executable $W/after-NAME-N.sh runs after the client's requests, with the address and the folder. Only the container started here is stopped. END is the time by which the last arm must be over.
set -uo pipefail; source "$(dirname "$0")/common.sh"
END=${END:?such as 2026-12-29T07:30:00Z} NEED=${NEED_GIB:-110} NAME=spark-ds41f-gap
[[ $(ulimit -l) == unlimited ]] || sudo -n prlimit --pid $$ --memlock=unlimited:unlimited || say "locked memory stays at $(ulimit -l) KiB"
sampler=; trap '[[ $sampler ]] && kill $sampler 2> /dev/null' EXIT
reference_temp=${REFERENCE_TEMP:-}
one() {
    local arm=$1 build=${1%-*} dir=$OUT/$1 mode=all minutes=33 code ready_at launched_at stopping_at n=1; [[ $arm == *-0 ]] && mode=start minutes=12; [[ $arm == *-p[0-9] ]] && mode=parts minutes=11
    grep -qx ok "$dir/client.txt" 2> /dev/null && return
    hold_is_ours; nothing_runs; local b=$W/builds/$build; [[ -e $b/repo/config/gap.local.json ]] || stop "no build $build"
    (( $(date +%s) + minutes * 60 < $(date -d "$END" +%s) )) || stop "$arm would not end before $END"
    while [[ -e $OUT/$arm.failed-$n ]]; do (( n++ )); done; [[ -e $dir ]] && mv "$dir" $OUT/$arm.failed-$n
    mkdir -p "$dir"
    for _ in $(seq 100); do (( $(free_mib) >= NEED * 1024 )) && break; sleep 3; done
    (( $(free_mib) >= NEED * 1024 )) || stop "only $(free_mib) MiB free before $arm"
    for _ in $(seq ${TEMP_WAITS:-24}); do [[ -z $reference_temp ]] && break; (( $(drive_temp) <= reference_temp + 3 )) && break; sleep 10; done
    [[ $mode != start && -z $reference_temp ]] && reference_temp=$(drive_temp)
    { date -u +%FT%TZ; echo "free $(free_mib) MiB; drive before: $(drive)"; } > "$dir/summary.txt"; nvidia-smi -q -d CLOCK,TEMPERATURE,PERFORMANCE,POWER > "$dir/gpu-before.txt" 2>&1
    say "$arm begins, free $(free_mib) MiB, drive $(drive_temp) C"
    ( while sleep 0.25; do echo "$(date +%s.%N | cut -c1-14) $(awk '/MemAvailable/{print $2}' /proc/meminfo)"; done > "$dir/available.txt" ) & sampler=$!
    local began=$SECONDS; cd $b/repo; cp config/gap.local.json "$dir/profile.json"; git log -1 --format='%h %s' > "$dir/commit.txt"; sudo -n rm -f $b/kv/kv_slots.bin
    bin/spark --cluster-config config/gap.local.json cluster start --apply --replace --change-shape --unqualified-shape > "$dir/start.txt" 2>&1; code=$?
    ready_at=$(date +%s); launched_at=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' $NAME 2> /dev/null)" +%s 2> /dev/null || echo 0); echo "start exit $code after $((SECONDS - began)) s, free $(free_mib) MiB" | tee -a "$dir/summary.txt"
    [[ $code == 0 && $mode == start ]] && echo ok > "$dir/client.txt"
    if [[ $code == 0 && $mode != start ]]; then timeout 1560 python3 $HERE/client.py http://127.0.0.1:8000 $W/prompts.json "$dir/client.json" $mode > "$dir/client.txt" 2>&1; echo "client exit $?" >> "$dir/summary.txt"; fi
    [[ $code == 0 && -x $W/after-$arm.sh ]] && { "$W/after-$arm.sh" http://127.0.0.1:8000 "$dir" > "$dir/after.txt" 2>&1; echo "after-$arm.sh exit $?" >> "$dir/summary.txt"; }
    stopping_at=$(date +%s); docker logs --timestamps $NAME > "$dir/engine.txt" 2>&1; bin/spark --cluster-config config/gap.local.json cluster stop --apply > "$dir/stop.txt" 2>&1
    kill $sampler 2> /dev/null; sampler=
    awk -v l=$launched_at -v r=$ready_at -v e=$stopping_at '{ k = $1 < l ? "tidying before the launch" : $1 < r ? "starting" : $1 < e ? "serving" : "stopping and tidying"; if (!(k in m) || $2 < m[k]) m[k] = $2 } END { for (k in m) printf "lowest MemAvailable while %s: %.2f GiB\n", k, m[k] / 1048576 }' "$dir/available.txt" >> "$dir/summary.txt"
    echo "drive after: $(drive)" >> "$dir/summary.txt"; grep -E " ERROR |Traceback|io_uring_submit failed" "$dir/engine.txt" | cut -c1-300 > "$dir/errors.txt"
    say "$arm: $(grep -hE '^start exit|^client exit|lowest' "$dir/summary.txt" | tr '\n' ';') client $(tail -1 "$dir/client.txt" 2> /dev/null), errors in the log: $(wc -l < "$dir/errors.txt"), $((SECONDS - began)) s in all"
    grep -qx ok "$dir/client.txt" 2> /dev/null || stop "$arm failed, see out/$arm"
}
(( $# )) || stop "which arms?"
for arm in "$@"; do one "$arm"; done
say "ALL ARMS DONE: $*"
