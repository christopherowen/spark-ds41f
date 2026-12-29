#!/bin/bash
# go.sh DIR PART DRIVE MANY OUT : a checkout of the pushed scripts of its own in ~/know-the-next-step/DIR, then one part
set -e
W=~/know-the-next-step/$1; P=experiments/2026-12-29-know-the-next-step; cd ~/know-the-next-step/repo; git fetch -q origin exp/2026-12-29-know-the-next-step
if [ ! -d $W ]; then mkdir -p $W/$P; for d in *; do [ $d = experiments ] || ln -s "$PWD/$d" $W/; done; for d in experiments/*; do [ $d = $P ] || ln -s "$PWD/$d" $W/experiments/; done; cp $P/*.json $W/$P/ 2>/dev/null || true; fi
for f in $(git ls-tree --name-only FETCH_HEAD $P/ | grep "\.py$"); do git show FETCH_HEAD:$f > $W/$f; done
cd $W/$P; export DATA=~/know-the-next-step-data OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 STACK=1 WORKERS=${WORKERS:-8} STEP=0.557 DRIVE=$3 MANY=$4 READS=1 NUMBA_CACHE_DIR=~/know-the-next-step/cache-$1-$3
nice ~/know-the-next-step/venv/bin/python gains.py depth none ~/know-the-next-step-data/names $2 > ~/know-the-next-step/$5 2>&1
