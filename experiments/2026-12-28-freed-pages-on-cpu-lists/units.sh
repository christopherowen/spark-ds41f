#!/usr/bin/env bash
# units.sh OUTDIR HOLDER BEFORE FIX: test_prompt_memory.py as FIX has it, on the code of BEFORE and of FIX, and then the program's
# long prompts. About 100 seconds; starts nothing under another holder.
out=$1 holder=$2 here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$out"; date -u +%T
[[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]] || { echo "the hold does not name $holder"; exit 1; }
TESTS_OF=$4 "$here/unit.sh" "$out/unit-old-code.txt" "$3"
"$here/unit.sh" "$out/unit-new-code.txt" "$4"; date -u +%T
(cd "$here/../.." && python3 -m unittest -q tests.test_kernel_readiness) 2>&1 | tee "$out/unit-readiness.txt" | tail -4
"$here/run.sh" "$out" "$holder" prompts | grep -vE '^ *[]{}"[]'; date -u +%T; docker ps -q | wc -l; echo finished
