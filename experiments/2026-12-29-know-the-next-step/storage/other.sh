#!/bin/bash
# other.sh PART OUT [mix|rows]: other.py of the pushed branch on the recorded boots that have that file, in a checkout of its own for each kind
K=${3:-mix}; P=experiments/2026-12-29-know-the-next-step; W=~/know-the-next-step/w-other-$1-$K; cd ~/know-the-next-step/repo
if [ ! -d $W ]; then mkdir -p $W/$P; for d in *; do [ $d = experiments ] || ln -s "$PWD/$d" $W/; done; for d in experiments/*; do [ $d = $P ] || ln -s "$PWD/$d" $W/experiments/; done; cp $P/*.json $W/$P/ 2>/dev/null; fi
for i in 1 2 3; do git fetch -q origin exp/2026-12-29-know-the-next-step:refs/other/$1-$K -f && break; sleep 2; done
R=$(git rev-parse refs/other/$1-$K); echo "scripts of $R"
for f in $(git ls-tree --name-only $R $P/ | grep "\.py$"); do git show $R:$f > $W/$f; done
cd $W/$P; export DATA=~/know-the-next-step-data OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 STACK=1 STEP=0.557 DRIVE=1 WINDOW=2 HELD=0 NUMBA_CACHE_DIR=~/know-the-next-step/cache-other-$1-$K
nice ~/know-the-next-step/venv/bin/python other.py $1 $(ls ~/know-the-next-step/rec/*/$K.pkl) > ~/know-the-next-step/$2 2>&1
