#!/usr/bin/env bash
# If the no-split arm reaches its sixth RIPAL run with no watch event, switch the window to the
# top-k gather check arm (then the PyNCCL gather, buffer and KV arms) without restoring production in
# between: stop drive3 without its EXIT trap, let run 6 finish, flush and collect as
# finish_arm does, sync the nodes to the new commit and start a new drive3. Otherwise leave
# drive3 to carry on (the no-split arm has events, so the split is not the whole story).
set -u
export TMPDIR=/tmp/c
REPO=$HOME/projects/spark-ds41f
LAB=$HOME/spark-lab/nan-origin
EXP=experiments/2026-12-11-nan-origin
ROOT=$REPO/results/private/nan-origin/hunt-1209-split2
OUT=$ROOT/tp4-1209-nanwatch-poison-nosplit
WINDOW=dgx1-1797035548
COMMIT=9d6d9bbc3ec
NODES="dgx1 dgx2 dgx3 dgx4"
URL=http://127.0.0.1:8000
LOG=$ROOT/drive.log
say() { echo "$(date -u +%FT%TZ) $*" >>"$LOG"; }
while :; do
  if grep -q "ripal tp4-1209-nanwatch-poison-nosplit hunt-6" "$LOG"; then break; fi
  if grep -q "arm tp4-1209-nanwatch-poison-nosplit:\|ending\|all arms done" "$LOG" || ! pgrep -f "drive3.sh $WINDOW hunt-1209-split2 " >/dev/null; then
    say "switch3: no-split arm ended before run 6 or drive3 stopped; not switching"; exit 0
  fi
  sleep 15
done
EV=$(grep "ripal hunt-5 exit" "$LOG" | grep -o "watch events so far [0-9]*" | grep -o "[0-9]*$")
if [ "${EV:-1}" != "0" ]; then say "switch3: no-split arm has $EV event records before run 6; not switching"; exit 0; fi
DPID=$(pgrep -f "drive3.sh $WINDOW hunt-1209-split2 ")
RPID=$(pgrep -f "ripal_arm.py.*--out-dir $OUT --label hunt-6")
if [ -z "$DPID" ] || [ -z "$RPID" ]; then say "switch3: driver '$DPID' or run '$RPID' not found; not switching"; exit 1; fi
kill -9 "$DPID"
say "switch3: no event in five runs; driver $DPID stopped without its restore (window stays open); run hunt-6 ($RPID) continues"
while kill -0 "$RPID" 2>/dev/null; do sleep 10; done
collect() {
  local total=0 c
  for n in $NODES; do
    ssh -o BatchMode=yes "$n" 'cat ~/projects/spark-ds41f/cache/nanwatch/rank*.jsonl 2>/dev/null' >"$OUT/nanwatch-$n.jsonl"
    c=$(grep -c '"kind": "event"' "$OUT/nanwatch-$n.jsonl"); total=$((total + c))
  done
  echo "$total"
}
say "ripal hunt-6 ended: $(grep -o '"corruption_flags": [0-9]*' "$OUT/hunt-6.jsonl" | tail -1); watch events so far $(collect)"
curl -s -m 600 "$URL/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","prompt":"Count from one to two thousand in words:","max_tokens":1500,"ignore_eos":true,"temperature":0}' >/dev/null
say "arm tp4-1209-nanwatch-poison-nosplit: watch events $(collect); quarantines in the engine log: $(ssh -o BatchMode=yes dgx1 'docker logs spark-ds41f 2>&1 | grep -c "numerical corruption"')"
for n in $NODES; do ssh -o BatchMode=yes "$n" 'docker logs spark-ds41f 2>&1' >"$OUT/engine-final-$n.log" 2>&1; done
cd "$REPO" && git fetch -q origin candidate-82 && git checkout -q --detach "$COMMIT" || { say "switch3: checkout failed; restoring"; cd "$REPO" && git checkout -q --detach origin/main && bin/spark --cluster-config config/cluster.json cluster sync --apply >>"$LOG" 2>&1; touch "$LAB/stop-beat"; python3 scripts/lab.py window close >>"$LOG" 2>&1; exit 1; }
cp "$EXP/hunt/drive3.sh" "$LAB/drive3.sh" && chmod +x "$LAB/drive3.sh"
bin/spark --cluster-config "$EXP/tp4-1209-nanwatch-checktopk.json" cluster sync --apply 2>&1 | grep -v WARN | tail -2 >>"$LOG"
say "switch3: starting drive3 hunt-1209-split3 at $COMMIT"
cd "$LAB" && setsid -f ./drive3.sh "$WINDOW" hunt-1209-split3 \
  "$EXP/tp4-1209-nanwatch-checktopk.json:4:2" \
  "$EXP/tp4-1209-nanwatch-poison-ncclgather.json:6:2" \
  "$EXP/tp4-1209-nanwatch-poison-buffers.json:4:2" \
  "$EXP/tp4-1209-nanwatch-poison-kv.json:4:2" </dev/null >/dev/null 2>&1
