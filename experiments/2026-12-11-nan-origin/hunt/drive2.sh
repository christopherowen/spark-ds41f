#!/usr/bin/env bash
# nan-origin hunt: RIPAL in a loop on candidate-82 r12 with the non-finite watch, inside a
# lab window opened by hand. Usage: drive.sh <window-id> [hours] [profile] [out-name]
# Stops at the cap (default 6 h), on ~/spark-request.json or $LAB/stop-hunt, or once two
# runs have produced watch events; then restores production and closes the window.
set -u
export TMPDIR=/tmp/c
mkdir -p "$TMPDIR"
WINDOW=$1
HOURS=${2:-6}
REPO=$HOME/projects/spark-ds41f
LAB=$HOME/spark-lab/nan-origin
PROFILE=${3:-experiments/2026-12-11-nan-origin/tp4-c82-r12-nanwatch.json}
RIPAL=$HOME/spark-lab/inputs/realmark-bf2ea3a/ripal.py
URL=http://127.0.0.1:8000
OUT=$REPO/results/private/nan-origin/${4:-hunt}
NODES="dgx1 dgx2 dgx3 dgx4"
mkdir -p "$OUT"
LOG=$OUT/drive.log
exec >>"$LOG" 2>&1
DEADLINE=$(( $(date +%s) + HOURS * 3600 ))

say() { echo "$(date -u +%FT%TZ) $*"; }

alive() { curl -sf -m 10 "$URL/v1/models" >/dev/null; }

requested() { [ -e "$HOME/spark-request.json" ] || [ -e "$HOME/spark-request" ] || [ -e "$LAB/stop-hunt" ]; }

save_logs() {  # $1: label
  for n in $NODES; do
    ssh -o BatchMode=yes "$n" 'docker logs spark-ds41f 2>&1' >"$OUT/engine-$1-$n.log" 2>&1
  done
  say "saved engine logs for $1"
}

collect() {  # copy every node's watch file; print the number of event records
  local total=0 c
  for n in $NODES; do
    ssh -o BatchMode=yes "$n" 'cat ~/projects/spark-ds41f/cache/nanwatch/rank*.jsonl 2>/dev/null' >"$OUT/nanwatch-$n.jsonl"
    c=$(grep -c '"kind": "event"' "$OUT/nanwatch-$n.jsonl")
    total=$((total + c))
  done
  echo "$total"
}

quarantines() {
  ssh -o BatchMode=yes dgx1 'docker logs spark-ds41f 2>&1 | grep -c "numerical corruption"'
}

flush() {  # >256 decode steps so the watch writes its last interval
  curl -s -m 600 "$URL/v1/completions" -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v4.1-flash","prompt":"Count from one to two thousand in words:","max_tokens":1500,"ignore_eos":true,"temperature":0}' \
    >/dev/null
}

wipe() {  # the container writes the watch files as root
  for n in $NODES; do
    ssh -o BatchMode=yes "$n" 'docker run --rm --entrypoint rm -v ~/projects/spark-ds41f/cache:/cache spark-ds41f:candidate-82-r12 -rf /cache/nanwatch'
  done
}

boot() {  # $1: label
  say "start watch arm ($1)"
  if [ "$1" = b1 ]; then  # a restart keeps appending to the same files
    wipe
  fi
  (cd "$REPO" && bin/spark --cluster-config "$PROFILE" cluster start --replace --apply) >"$OUT/start-$1.log" 2>&1
  local code=$?
  say "start ($1) exit $code; alive=$(alive && echo yes || echo no)"
  return $code
}

restore() {
  say "restoring production"
  [ -n "${RUN_PID:-}" ] && kill "$RUN_PID" 2>/dev/null
  alive && flush
  say "final watch events: $(collect); quarantines in the engine log: $(quarantines)"
  save_logs final
  (cd "$REPO" && git fetch -q origin && git checkout -q --detach origin/main \
     && bin/spark --cluster-config config/cluster.json cluster sync --apply) >"$OUT/restore-sync.log" 2>&1
  say "production sync exit $?"
  touch "$LAB/stop-beat"
  (cd "$REPO" && python3 scripts/lab.py window close) >"$OUT/restore-close.log" 2>&1
  say "window close exit $?"
}
trap restore EXIT

say "hunt: window $WINDOW, cap ${HOURS} h, profile $PROFILE at $(cd "$REPO" && git rev-parse HEAD)"
boot b1 || exit 1
i=0
event_runs=0
seen=0
while :; do
  if requested; then say "cluster requested or stop-hunt; ending"; break; fi
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then say "cap reached; ending"; break; fi
  i=$((i + 1))
  label="hunt-$i"
  if ! alive; then
    say "engine not answering before $label; saving logs and restarting"
    save_logs "dead-before-$label"
    boot "restart-before-$label" || exit 1
  fi
  say "ripal $label"
  python3 "$LAB/ripal_arm.py" "$URL" --ripal "$RIPAL" --out-dir "$OUT" --label "$label" \
    >"$OUT/$label.jsonl" 2>&1 &
  RUN_PID=$!
  while kill -0 "$RUN_PID" 2>/dev/null; do
    if requested; then say "cluster requested during $label; stopping it"; kill "$RUN_PID"; break; fi
    sleep 30
  done
  wait "$RUN_PID"
  code=$?
  RUN_PID=
  events=$(collect)
  q=$(quarantines)
  say "ripal $label exit $code: $(grep -o '"corruption_flags": [0-9]*' "$OUT/$label.jsonl" | tail -1); watch events so far $events; quarantines so far $q"
  if [ "$events" -gt "$seen" ]; then
    event_runs=$((event_runs + 1))
    seen=$events
    say "new watch events in $label ($event_runs runs with events)"
    [ "$event_runs" -ge 2 ] && { say "two runs with events; ending"; break; }
  fi
done
