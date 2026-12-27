#!/bin/bash
# run.sh TAG: one boot's requests, always in this order, on the head node. Results in ~/spark-lab/agents/temp0-repeatability/out/.
cd ~/spark-lab/agents/temp0-repeatability/repo
U=http://127.0.0.1:8000 X=experiments O=../out/$1
until curl -sf -m 2 $U/health >/dev/null; do sleep 2; done
mark() { date -u "+%FT%TZ $1" | tee -a $O-marks.txt; }
mark "fresh repeat";  python3 $X/2026-12-27-temp0-repeatability/repeat.py $U $O-fresh.json  > $O-fresh.txt  2>&1; tail -1 $O-fresh.txt
mark "check";         python3 $X/2026-12-24-saved-prompt-end/check.py $U                    > $O-check1.txt 2>&1; tail -1 $O-check1.txt
mark "served repeat"; python3 $X/2026-12-27-temp0-repeatability/repeat.py $U $O-served.json > $O-served.txt 2>&1; tail -1 $O-served.txt
mark "check again";   python3 $X/2026-12-24-saved-prompt-end/check.py $U                    > $O-check2.txt 2>&1; tail -1 $O-check2.txt
mark "end"
