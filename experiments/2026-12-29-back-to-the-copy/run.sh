#!/bin/bash
# Every run of the record, CPU only: run.sh TOKENIZER.json FOUR.json EDITS.ids.jsonl RECORDED.ids.jsonl OUT_DIR
# FOUR.json from four.py texts; the two .ids.jsonl from sets.py of 2026-12-27-copy-drafts-learn-edits (edits: `sets.py edits`, base 01a738b523c; recorded: our engine's own replies).
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd); tok=$1 four=$2 edits=$3 ours=$4 out=$5; cd "$code"; mkdir -p "$out"
fit() { case $1 in a) echo 4,.5,.2 2.8,1.5,.3;; b) echo 4.4,1,.4 2.4,1.2,.2;; c) echo 3.4,.8,.2 3,1.2,.3;; esac; }
for f in a b c; do python3 four.py ids "$tok" "$four" "$out/words.json" $(fit $f) > "$out/four-$f.ids.jsonl"; python3 back.py "$out/four-$f.json" 30 "$out/four-$f.ids.jsonl" > "$out/four-$f.txt"; done
SAME=1 python3 back.py "$out/four-a-old-words.json" 30 "$out/four-a.ids.jsonl" > "$out/four-a-old-words.txt"
python3 back.py "$out/edits.json" 3 "$edits" > "$out/edits.txt"; python3 back.py "$out/ours.json" 2 "$ours" > "$out/ours.txt"
SAME=1 python3 back.py "$out/edits-old-words.json" 3 "$edits" > "$out/edits-old-words.txt"; SAME=1 python3 back.py "$out/ours-old-words.json" 2 "$ours" > "$out/ours-old-words.txt"
python3 table.py "$edits" > "$out/old-place-edits.txt"; python3 table.py "$ours" > "$out/old-place-ours.txt"
for n in edit-code edit-prose copy-code copy-prose; do for r in "today" "all: old place, drafter, words"; do python3 show.py "$out/four-a.ids.jsonl" "$out/words.json" $n "$r" 1; done; done > "$out/lengths.txt"
python3 show.py "$out/four-a.ids.jsonl" "$out/words.json" edit-code "today" 1 300 > "$out/edit-code-today.txt"
python3 show.py "$out/four-a.ids.jsonl" "$out/words.json" edit-code "all: old place, drafter, words" 1 300 > "$out/edit-code-all.txt"
