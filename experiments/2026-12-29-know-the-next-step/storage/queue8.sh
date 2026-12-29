#!/bin/bash
cd ~/know-the-next-step
while bash q.sh | grep -q "^pack"; do sleep 2; done
export WORKERS=12 WINDOW=2 HELD=0
bash go.sh w-pack pack 1 4 pack-4.txt
for s in 5869 10240; do for m in 2 4; do SLOTS=$s bash go.sh w-row-$s row 1 $m row-$s-$m.txt; done; done
SLOTS=5869 bash go.sh w-row-5869 row 1 1 row-5869-1.txt
(cd w-row-5869/experiments/2026-12-29-know-the-next-step && export DATA=~/know-the-next-step-data OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 STACK=1 STEP=0.557 DRIVE=1 NUMBA_CACHE_DIR=~/know-the-next-step/cache-w-row-5869-1; nice ~/know-the-next-step/venv/bin/python other.py ~/replay-prompt-victims/runs/rec-base/mix.pkl ~/replay-prompt-victims/runs/rec-a2/mix.pkl > ~/know-the-next-step/other.txt 2>&1)
SLOTS=5869 JOIN=0 bash go.sh w-row-5869 row 1 4 row-together-5869-4.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 4 price-10240-4.txt
SLOTS=5869 bash go.sh w-price-5869 price 1 1 price-5869-1.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 1 price-10240-1.txt
bash go.sh w-stay stay 1 1 stay-proven-1.txt
bash go.sh w-stay stay 1 4 stay-proven-4.txt
bash go.sh w-rate rate 1 1 rate-proven-1.txt
bash go.sh w-rate rate 1 4 rate-proven-4.txt
