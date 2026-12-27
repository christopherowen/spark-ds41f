#!/bin/bash
# run.sh TAG [check]: one boot's requests, always in this order, on the head node. Results in ~/spark-lab/agents/temp0-repeatability/out/.
# repeat.py on the fresh engine, mixed.py, repeat.py on the engine that has served, mixed.py again; with "check", check.py last.
cd ~/spark-lab/agents/temp0-repeatability/x || exit 1
U=http://127.0.0.1:8000 O=../out/$1 T=2026-12-27-temp0-repeatability
exec > $O-marks.txt 2>&1
until curl -sf -m 2 $U/health >/dev/null; do sleep 2; done
step() { date -u "+%FT%TZ $1"; shift; python3 "$@" > $O-$N.txt 2>&1; tail -1 $O-$N.txt | cut -c1-400; }
N=fresh;  step "fresh repeat"  $T/repeat.py $U $O-$N.json --cases short
N=mixed1; step "mixed"         $T/mixed.py  $U $O-$N.json
N=served; step "served repeat" $T/repeat.py $U $O-$N.json
N=mixed2; step "mixed again"   $T/mixed.py  $U $O-$N.json
[ "$2" = check ] && { N=check; step "check" 2026-12-24-saved-prompt-end/check.py $U; }
date -u "+%FT%TZ end"
