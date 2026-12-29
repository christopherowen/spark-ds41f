#!/bin/bash
# one request: true names 1, 2, 3, 8 layers and a whole step ahead; first at today's GPU time, then with the drive's share brought to 100 ms a step as well; then own uses with four and two requests
while pgrep -u $USER -f "gains.py depth none .* chain" > /dev/null; do sleep 2; done
cd ~/know-the-next-step/repo && git fetch -q origin exp/2026-12-29-know-the-next-step && git show FETCH_HEAD:experiments/2026-12-29-know-the-next-step/walk.py > ../walk.new && git show FETCH_HEAD:experiments/2026-12-29-know-the-next-step/gains.py > ../gains.new
rm -rf ../work2 && cp -r experiments/2026-12-29-know-the-next-step ../work2-tmp && mkdir -p ../work2/experiments && mv ../work2-tmp ../work2/experiments/2026-12-29-know-the-next-step
for d in experiments/*; do [ "$(basename $d)" = 2026-12-29-know-the-next-step ] || ln -s "$PWD/$d" ../work2/experiments/; done
for d in *; do [ $d = experiments ] || ln -s "$PWD/$d" ../work2/; done
mv ../walk.new ../work2/experiments/2026-12-29-know-the-next-step/walk.py; mv ../gains.new ../work2/experiments/2026-12-29-know-the-next-step/gains.py
cd ../work2/experiments/2026-12-29-know-the-next-step
export DATA=~/know-the-next-step-data OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 STACK=1 WORKERS=8 STEP=0.557
py="nice $HOME/know-the-next-step/venv/bin/python gains.py"; N=~/know-the-next-step-data/names; O=~/know-the-next-step
for x in "$@"; do
  IFS=: read what drive many <<< "$x"; export DRIVE=$drive MANY=$many NUMBA_CACHE_DIR=$O/cache-$drive; [ $drive = 1 ] && export NUMBA_CACHE_DIR=$O/cache-b
  case $what in oracle|uses|limits|chain|wrong|after) $py depth none $N $what;; *) $py $what none $N;; esac > $O/$what-$drive-$many.txt 2>&1
done
