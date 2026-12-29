#!/usr/bin/env bash
# waits for the running replays of short10.py with r8.txt, then the rows of a prompt that count for its answer
while [[ $(ps -o args= -C python3 | grep -c "short10.py runs/rec-.* r8.txt") -gt 0 ]]; do sleep 20; done
for r in rec-base rec-a2; do nice -n 10 /tmp/draft-price-replay/venv/bin/python3 groups3.py runs/$r > groups3-$r.txt 2>&1; done
date -u +%T > groups3.done
