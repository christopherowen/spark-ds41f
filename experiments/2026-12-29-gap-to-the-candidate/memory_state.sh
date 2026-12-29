#!/usr/bin/env bash
# memory_state.sh FOLDER   The node's memory at this moment, for memory_state.py: a copy of the kernel's flags of every page (0.1 s), the free lists and /proc/meminfo. Reads only.
mkdir -p "$1" && cd "$1" || exit 1
{ date -u +%FT%TZ; uptime; docker ps --format '{{.Names}} {{.Status}}'; } > when.txt
sudo -n cat /proc/kpageflags > kpageflags; cat /proc/buddyinfo > buddyinfo.txt; sudo -n cat /proc/pagetypeinfo > pagetypeinfo.txt; cat /proc/meminfo > meminfo.txt; sudo -n cat /proc/iomem | grep "System RAM" > iomem.txt
