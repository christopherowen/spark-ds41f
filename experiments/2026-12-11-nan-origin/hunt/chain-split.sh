#!/usr/bin/env bash
# Hand over from the combined poison hunt (drive2.sh) to the split arms (drive3.sh): stop
# the hunt once RIPAL run 4 ends, let it restore production and close its window, then open
# a new window and run the no-overlap, buffers-only and KV-only arms back to back.
set -u
export TMPDIR=/tmp/c
REPO=$HOME/projects/spark-ds41f
LAB=$HOME/spark-lab/nan-origin
COMMIT=88402e1699e
EXP=experiments/2026-12-11-nan-origin
LOG=$REPO/results/private/nan-origin/chain-split.log
exec >>"$LOG" 2>&1
say() { echo "$(date -u +%FT%TZ) $*"; }
while pgrep -f "ripal_arm.py.*--label hunt-4\b" >/dev/null; do sleep 5; done
touch "$LAB/stop-hunt"
say "run 4 ended; stop-hunt set"
while pgrep -f "drive2.sh dgx1-1797032918" >/dev/null; do sleep 10; done
rm -f "$LAB/stop-hunt"
say "combined hunt ended: $(tail -1 "$REPO/results/private/nan-origin/hunt-1209-poison/drive.log")"
if [ -e "$HOME/spark-hold.json" ] || [ -e "$HOME/spark-request.json" ]; then
  say "hold or request present; not opening a window"; cat "$HOME/spark-hold.json" "$HOME/spark-request.json" 2>/dev/null; exit 1
fi
cd "$REPO" && git fetch -q origin && git checkout -q --detach origin/main
python3 scripts/lab.py window open --note "nan-origin: split poison arms on 1209 (driven by hand)" || { say "window open failed"; exit 1; }
WINDOW=$(python3 -c 'import json,pathlib; print(json.loads((pathlib.Path.home()/"spark-hold.json").read_text())["window"])')
say "window $WINDOW"
cd "$LAB" && sed -i "s|hold\[\"current\"\] = .*|hold[\"current\"] = \"nan-origin: split poison arms (driven by hand)\"|" beat.py
rm -f stop-beat
setsid -f ./beat-loop.sh "$WINDOW" </dev/null >>beat.log 2>&1
cd "$REPO" && git fetch -q origin candidate-82 && git checkout -q --detach "$COMMIT" || { say "checkout failed"; exit 1; }
cp "$EXP/hunt/drive3.sh" "$LAB/drive3.sh" && chmod +x "$LAB/drive3.sh"
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-poison-nooverlap.json" cluster sync --apply 2>&1 | grep -v WARN | tail -3
say "starting drive3"
cd "$LAB" && setsid -f ./drive3.sh "$WINDOW" hunt-1209-split \
  "$EXP/tp4-1209-nanwatch-poison-nooverlap.json:4:2" \
  "$EXP/tp4-1209-nanwatch-poison-buffers.json:4:2" \
  "$EXP/tp4-1209-nanwatch-poison-kv.json:4:2" </dev/null >/dev/null 2>&1
sleep 5
pgrep -af "drive3|beat-loop" | grep -v pgrep
