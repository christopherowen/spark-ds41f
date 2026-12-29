#!/usr/bin/env bash
# each driver with a limit in seconds, one after another; nothing starts after 20:15 UTC
cd ~/kernel-limits/src; R=$HOME/kernel-limits/results/s3; T=experiments/2026-12-28-kernel-limits-by-shape/tools
go() { local name=$1 most=$2; shift 2; [[ $(date -u +%H%M) < 2015 ]] || { echo "$(date -u +%T) no time for $name" >> $R/session.log; return; }
  echo "$(date -u +%T) start $name" >> $R/session.log; ( sleep $most; docker stop -t 2 kernel-limits ) > /dev/null 2>&1 & local w=$!
  bash $T/run.sh $R/$name.jsonl "$@" > /dev/null 2>&1; local code=$?; pkill -P $w; kill $w 2>/dev/null; sleep 3
  echo "$(date -u +%T) $name exit $code $(grep -c DIFFERENT $R/$name.txt) different" >> $R/session.log; }
export MODEL_DIR=/home/admin/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe
go expert-routes-real-1 420 expert_routes.py 1 fused72 fused96 packed144 both2 both2packed
go expert-routes-real-4 170 expert_routes.py 4 fused72 fused96 packed144 both2 both2packed
go expert-tiers-real-1 300 expert_tiers.py 1
echo "$(date -u +%T) done" >> $R/session.log
