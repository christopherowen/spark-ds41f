#!/usr/bin/env bash
# each driver with a limit in seconds, one after another; nothing starts after 20:15 UTC
cd ~/kernel-limits/src; R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
go() { local name=$1 most=$2; shift 2; [[ $(date -u +%H%M) < 2015 ]] || { echo "$(date -u +%T) no time for $name" >> $R/session.log; return; }
  echo "$(date -u +%T) start $name" >> $R/session.log; ( sleep $most; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & local w=$!
  bash $T/run.sh $R/$name.jsonl "$@" > /dev/null 2>&1; local code=$?; pkill -P $w; kill $w 2>/dev/null; sleep 3
  echo "$(date -u +%T) $name exit $code $(grep -c DIFFERENT $R/$name.txt) different" >> $R/session.log; }
go attention-16 100 mla_rows.py 16
go head-tall 100 head_rows.py 130
go plan-1m-b 200 scorer_rows.py plan 1048576 candidates
echo "$(date -u +%T) start tests" >> $R/session.log
( sleep 700; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & w=$!
bash $T/run.sh $R/tests.txt test $(cat ~/kernel-limits/tests.list) > /dev/null 2>&1
pkill -P $w; kill $w 2>/dev/null
echo "$(date -u +%T) tests: $(tail -1 $R/tests.txt)" >> $R/session.log
