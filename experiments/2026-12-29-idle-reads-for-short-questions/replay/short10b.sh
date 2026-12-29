export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY="nice /tmp/draft-price-replay/venv/bin/python3"
while [ ! -e short9.done ]; do sleep 5; done
$PY short10.py runs/rec-base r5.txt 8 recorded 5640 > short10-one-rec-base.txt 2>&1 &
$PY short10.py runs/rec-a2 r6.txt 4 recorded 10240 > short10-two-rec-a2.txt 2>&1
wait
$PY short10.py runs/rec-base r6.txt 4 "shuffled 1" 10240 > short10-two-rec-base-shuffled.txt 2>&1 &
$PY short10.py runs/rec-a2 r6.txt 4 "shuffled 2" 5640 > short10-one-rec-a2-shuffled.txt 2>&1
wait
echo done > short10.done
