cd ~/replay-prompt-victims; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; P=/tmp/draft-price-replay/venv/bin/python3
nice $P short10.py runs/rec-base r8.txt 4 recorded 10240 > short10-r8-two-rec-base.txt 2>&1 &
nice $P short10.py runs/rec-a2 r8.txt 4 recorded 10240 > short10-r8-two-rec-a2.txt 2>&1 &
wait; touch short10c.done
