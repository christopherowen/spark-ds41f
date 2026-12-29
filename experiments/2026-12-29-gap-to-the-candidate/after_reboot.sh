#!/usr/bin/env bash
# HOLD=... END=... after_reboot.sh ARM...   The same short starts as run.sh, right after a reboot, with the state of the memory (memory_state.sh) at four moments of each start in $W/reboot/ARM-*:
# before (nothing runs), launched (after the start has tidied the memory, before the engine takes any), ready, and stopped.
set -uo pipefail; source "$(dirname "$0")/common.sh"; R=$W/reboot; mkdir -p $R
hold_is_ours
{ date -u +%FT%TZ; uptime; uname -r; head -1 /proc/driver/nvidia/version; for f in /proc/sys/vm/{min_free_kbytes,swappiness,overcommit_memory,percpu_pagelist_high_fraction} /sys/kernel/mm/transparent_hugepage/enabled; do echo "$f $(cat $f)"; done
  cat /proc/swaps; echo "failed units:"; systemctl --failed --no-legend; echo "services:"; systemctl list-units --all --no-legend | grep -iE "fan|spark|nvidia"; docker ps -a --format '{{.Names}} {{.Status}}' | head -20
  nvidia-smi -q -d CLOCK,TEMPERATURE,PERFORMANCE,POWER; } > "$R/node-$(date -u +%H%M%S).txt" 2>&1
for arm in "$@"; do
    [[ -e $W/after-$arm.sh ]] && stop "a hook $W/after-$arm.sh would run"
    [[ -e $OUT/$arm ]] && stop "$arm exists"
    bash $HERE/memory_state.sh $R/$arm-before
    ( for what in "launched:launched [0-9a-f]:start.txt" "ready:start exit 0:summary.txt"; do IFS=: read -r name text file <<< "$what"
          for _ in $(seq 3000); do grep -q "$text" $OUT/$arm/$file 2> /dev/null && { bash $HERE/memory_state.sh $R/$arm-$name; break; }; sleep 0.2; done; done ) & watcher=$!
    bash $HERE/run.sh "$arm"; code=$?; kill $watcher 2> /dev/null
    sleep 5; bash $HERE/memory_state.sh $R/$arm-stopped
    (( code == 0 )) || stop "$arm ended with $code"
done
say "AFTER REBOOT DONE: $*"
