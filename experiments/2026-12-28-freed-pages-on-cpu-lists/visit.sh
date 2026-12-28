#!/usr/bin/env bash
# visit.sh OUTDIR HOLDER BEFORE TESTS FIX: the program, then test_prompt_memory.py on three commits: as it was, with the
# corrected reading in the tests, and with the change in the code. About 6 minutes; starts nothing under another holder.
out=$1 holder=$2 here=$(cd "$(dirname "$0")" && pwd); date -u +%T
"$here/run.sh" "$out" "$holder" || exit 1
for arm in "before $3" "tests $4" "fix $5"; do set -- $arm; date -u +%T; "$here/unit.sh" "$out/unit-$1.txt" "$2"; done
date -u +%T; docker ps -q | wc -l
