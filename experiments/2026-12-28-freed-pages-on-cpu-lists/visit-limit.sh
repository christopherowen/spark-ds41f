#!/usr/bin/env bash
# visit-limit.sh OUTDIR HOLDER NEW: limits.sh with 0, 128 and 768 in both orders, and then the prompt memory tests of commit NEW, five
# times. CHANGES A SETTING OF THE NODE (see limits.sh) and puts it back. About 14 minutes.
out=$1 holder=$2 new=$3 here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"; date -u +%T
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || { echo "the hold does not name $holder"; exit 1; }
"$here/limits.sh" "$out" "$holder" 0 128 768 768 128 0
for i in 1 2 3 4 5; do "$here/unit.sh" "$out/unit-$i.txt" "$new" -s tests/test_prompt_memory.py; grep -ho "MiB: .*" "$out/unit-$i.txt"; done
date -u +%T; echo "setting now: $(< /proc/sys/vm/percpu_pagelist_high_fraction)"; docker ps -q | wc -l; echo finished
