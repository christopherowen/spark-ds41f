#!/bin/bash
# Memory timings of one node with no engine on it, from the deployment checkout: memory_ab.sh <output file>
# Every arm starts from scrambled memory: "today" = the cleanup cluster start had before, "halves" = that and the sort.
set -uo pipefail
tools=experiments/2026-12-27-page-kind-sort/tools work=~/spark-lab/agents/page-kind-sort
nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "a process holds the GPU"; exit 1; }
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -o $work/page_kind_classify $tools/page_kind_classify.cu -lcuda || exit 1
gcc -O2 -pthread -o $work/find_markers $tools/find_markers.c || exit 1
for arm in today halves halves today; do
  echo "######## $arm"
  sudo -n python3 $tools/sort_free_memory.py --order mixed
  python3 $tools/todays_cleanup.py | sudo -n sh
  [ $arm = halves ] && sudo -n python3 - < spark_ds41f/free_memory.py
  (cd $work && LOCATE=1 timeout -k 5 90 ./page_kind_classify 64 malloc 0 0 auto) 2>&1 | grep -E "==|changes|^  [LU0-9]|8 warps|rror"
done > "$1" 2>&1
echo "huge pages left: $(cat /sys/kernel/mm/hugepages/*/nr_hugepages | tr '\n' ' ')" >> "$1"
