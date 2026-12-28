#!/bin/bash
# run.sh TAG [check|short|mid|late]: one boot's requests, always in this order, on the head node. Results in ~/spark-lab/agents/temp0-repeatability/out/.
# solo.py on the fresh engine, mixed.py, then solo.py, repeat.py and mixed.py on the engine that has served; with "check", check.py last; "short" ends after the first check, "mid" after the first mixed load, "late" with check.py after it.
cd ~/spark-lab/agents/temp0-repeatability/x || exit 1
U=http://127.0.0.1:8000 O=../out/$1 T=2026-12-27-temp0-repeatability
exec > $O-marks.txt 2>&1
until curl -sf -m 2 $U/health >/dev/null; do sleep 2; done
step() { date -u "+%FT%TZ $1"; shift; python3 "$@" > $O-$N.txt 2>&1; tail -1 $O-$N.txt | cut -c1-400; }
N=hash;   step "benchmark's hash"          $T/bench_hash.py $U $O-$N.json --times 2
N=solo1;  step "benchmark's check, fresh"  $T/solo.py   $U $O-$N.json --rounds 4
[ "$2" = short ] && { date -u "+%FT%TZ end"; exit; }
N=mixed1; step "mixed"                     $T/mixed.py  $U $O-$N.json
[ "$2" = mid ] && { date -u "+%FT%TZ end"; exit; }
[ "$2" = late ] && { N=check; step "check" 2026-12-24-saved-prompt-end/check.py $U; date -u "+%FT%TZ end"; exit; }
N=solo2;  step "benchmark's check, served" $T/solo.py   $U $O-$N.json --rounds 4
N=served; step "repeat, served"            $T/repeat.py $U $O-$N.json --cases short
N=mixed2; step "mixed again"               $T/mixed.py  $U $O-$N.json
[ "$2" = check ] && { N=check; step "check" 2026-12-24-saved-prompt-end/check.py $U; }
date -u "+%FT%TZ end"
