#!/bin/bash
# q.sh: my replays; q.sh kill PART: ends my replay of that part, by its process ids
list() { ps -u $USER -o pid,ppid,etime,args | grep "venv/bin/python gains.py depth none" | grep -v grep; }
if [ "$1" = kill ]; then list | awk -v w=$2 '$NF==w {print $1}' | tee /dev/stderr | xargs -r kill; sleep 1; fi
list | awk '{n[$NF]++; t[$NF]=$3} END {for (k in n) print k, n[k], t[k]}'
ps -u $USER -o pid,etime,args | grep "bash.*\(half\|queue[0-9]\|go\).sh" | grep -v grep | cut -c1-120
