#!/usr/bin/env bash
# one Spark, recorded order: the share from 0.4 and the root of both from 0.3, side by side on both recordings
for r in rec-base rec-a2; do nice -n 5 /tmp/draft-price-replay/venv/bin/python3 short10.py runs/$r r9.txt 3 recorded 5640 > short10-r9-one-$r.txt 2>&1 & done; wait
date -u +%T > short10-r9.done
