#!/bin/bash
cd ~/know-the-next-step/repo && git fetch -q origin exp/2026-12-29-names-while-a-layer-waits && T=~/know-the-next-step/w-unit && rm -rf $T && mkdir -p $T && git archive FETCH_HEAD packages/spark_ds41/spark_ds41 packages/spark_ds41/tests/test_names_ahead.py | tar -x -C $T && cd $T/packages/spark_ds41 && OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. nice ~/know-the-next-step/venv/bin/python -m pytest -p no:cacheprovider -q -rs tests/test_names_ahead.py > ~/know-the-next-step/unit.txt 2>&1
echo "exit $?" >> ~/know-the-next-step/unit.txt
