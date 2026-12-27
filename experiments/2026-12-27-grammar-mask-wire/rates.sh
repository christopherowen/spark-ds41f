#!/usr/bin/env bash
# rates.sh BOOT ARMS "STREAMS..." : on the head, the same prompts at three rates of the engine's queue,
# there and back, in one boot. Writes BOOT.jsonl; the label of a round is BOOT-RATE.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); load=$here/../2026-12-27-redraw-refused-tokens/load.py
out=${OUT:-$HOME/spark-lab/agents/grammar-mask-wire}
trap 'bash "$here/link.sh" open 0' EXIT
run() { python3 "$load" http://127.0.0.1:8000 "$out/$1.jsonl" --label "$1-$2" --streams "$4" --rounds 1 --tokens "${TOKENS:-256}" --arms "$3"; }
python3 "$load" http://127.0.0.1:8000 "$out/$1.warm.jsonl" --label warm --streams 8,32 --rounds 1 --tokens 64 --arms "$2" > /dev/null
for streams in $3; do
  for rate in open 9500mbit 2350mbit 2350mbit 9500mbit open; do
    bash "$here/link.sh" $rate 120 > /dev/null
    echo "== x$streams $rate"
    run "$1" $rate "$2" $streams
  done
done
