#!/usr/bin/env bash
# waits for last.sh, then the last timings and the tests; nothing starts after 20:15 UTC
R=$HOME/kernel-limits/results/s3
while pgrep -f "^bash /home/admin/kernel-limits/last.sh$" > /dev/null; do sleep 2; done
cd ~/kernel-limits/src; git pull -q --ff-only; echo "$(date -u +%T) at $(git log --format=%h -1)" >> $R/session.log
sed "/^go /d; /^export MODEL_DIR/d; /^echo .*done/d" ~/kernel-limits/last.sh > ~/kernel-limits/more.sh
cat >> ~/kernel-limits/more.sh <<"X"
go attention-16 100 mla_rows.py 16
go head-tall 100 head_rows.py 130
go plan-1m-b 200 scorer_rows.py plan 1048576 candidates
echo "$(date -u +%T) start tests" >> $R/session.log
( sleep 700; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & w=$!
bash $T/run.sh $R/tests.txt test $(cat ~/kernel-limits/tests.list) > /dev/null 2>&1
pkill -P $w; kill $w 2>/dev/null
echo "$(date -u +%T) tests: $(tail -1 $R/tests.txt)" >> $R/session.log
X
bash ~/kernel-limits/more.sh
