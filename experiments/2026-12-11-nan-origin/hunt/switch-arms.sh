#!/usr/bin/env bash
# Switch from drive3's no-overlap arm (run hunt-2) to a new drive3 that runs the no-split arm
# first, inside the same window, without restoring production in between: stop the driver
# without its EXIT trap, let the running RIPAL run finish, flush and collect the arm as
# finish_arm does, sync the nodes to the new commit and start the new driver.
set -u
export TMPDIR=/tmp/c
REPO=$HOME/projects/spark-ds41f
LAB=$HOME/spark-lab/nan-origin
EXP=experiments/2026-12-11-nan-origin
ROOT=$REPO/results/private/nan-origin/hunt-1209-split
OUT=$ROOT/tp4-1209-nanwatch-poison-nooverlap
WINDOW=dgx1-1797035548
COMMIT=cbd0ace9d59
NODES="dgx1 dgx2 dgx3 dgx4"
URL=http://127.0.0.1:8000
exec >>"$ROOT/drive.log" 2>&1
say() { echo "$(date -u +%FT%TZ) $*"; }
DPID=$(pgrep -f "drive3.sh $WINDOW hunt-1209-split ")
RPID=$(pgrep -f "ripal_arm.py.*--out-dir $OUT --label hunt-2")
if [ -z "$DPID" ] || [ -z "$RPID" ]; then say "switch: driver '$DPID' or run '$RPID' not found; not switching"; exit 1; fi
kill -9 "$DPID"
say "switch: driver $DPID stopped without its restore (window stays open); run hunt-2 ($RPID) continues"
while kill -0 "$RPID" 2>/dev/null; do sleep 10; done
collect() {
  local total=0 c
  for n in $NODES; do
    ssh -o BatchMode=yes "$n" 'cat ~/projects/spark-ds41f/cache/nanwatch/rank*.jsonl 2>/dev/null' >"$OUT/nanwatch-$n.jsonl"
    c=$(grep -c '"kind": "event"' "$OUT/nanwatch-$n.jsonl"); total=$((total + c))
  done
  echo "$total"
}
say "ripal hunt-2 ended: $(grep -o '"corruption_flags": [0-9]*' "$OUT/hunt-2.jsonl" | tail -1); watch events so far $(collect)"
curl -s -m 600 "$URL/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","prompt":"Count from one to two thousand in words:","max_tokens":1500,"ignore_eos":true,"temperature":0}' >/dev/null
say "arm tp4-1209-nanwatch-poison-nooverlap: watch events $(collect); quarantines in the engine log: $(ssh -o BatchMode=yes dgx1 'docker logs spark-ds41f 2>&1 | grep -c "numerical corruption"')"
for n in $NODES; do ssh -o BatchMode=yes "$n" 'docker logs spark-ds41f 2>&1' >"$OUT/engine-final-$n.log" 2>&1; done
cd "$REPO" && git fetch -q origin candidate-82 && git checkout -q --detach "$COMMIT" || { say "switch: checkout failed; restoring"; cd "$REPO" && git checkout -q --detach origin/main && bin/spark --cluster-config config/cluster.json cluster sync --apply; touch "$LAB/stop-beat"; python3 scripts/lab.py window close; exit 1; }
cp "$EXP/hunt/drive3.sh" "$LAB/drive3.sh" && chmod +x "$LAB/drive3.sh"
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-poison-nosplit.json" cluster sync --apply 2>&1 | grep -v WARN | tail -2
say "switch: starting drive3 hunt-1209-split2 at $COMMIT"
cd "$LAB" && setsid -f ./drive3.sh "$WINDOW" hunt-1209-split2 \
  "$EXP/tp4-1209-nanwatch-poison-nosplit.json:6:2" \
  "$EXP/tp4-1209-nanwatch-poison-buffers.json:4:2" \
  "$EXP/tp4-1209-nanwatch-poison-kv.json:4:2" </dev/null >/dev/null 2>&1
