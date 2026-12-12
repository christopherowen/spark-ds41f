#!/usr/bin/env bash
# nan-origin: several watch arms back to back inside one lab window opened by hand, each for
# up to RUNS RIPAL runs or until EVENT_RUNS runs have produced watch events; then restores
# production and closes the window. Same RIPAL loop, collection and restore as drive2.sh.
# Usage: drive3.sh <window-id> <out-name> <profile>:<runs>:<event-runs> ...
# Stops early at four hours, on ~/spark-request.json or $LAB/stop-hunt.
set -u
export TMPDIR=/tmp/c
mkdir -p "$TMPDIR"
WINDOW=$1
NAME=$2
shift 2
REPO=$HOME/projects/spark-ds41f
LAB=$HOME/spark-lab/nan-origin
RIPAL=$HOME/spark-lab/inputs/realmark-bf2ea3a/ripal.py
URL=http://127.0.0.1:8000
ROOT=$REPO/results/private/nan-origin/$NAME
NODES="dgx1 dgx2 dgx3 dgx4"
mkdir -p "$ROOT"
exec >>"$ROOT/drive.log" 2>&1
DEADLINE=$(( $(date +%s) + 4 * 3600 ))
OUT=$ROOT

say() { echo "$(date -u +%FT%TZ) $*"; }

alive() { curl -sf -m 10 "$URL/v1/models" >/dev/null; }

requested() { [ -e "$HOME/spark-request.json" ] || [ -e "$HOME/spark-request" ] || [ -e "$LAB/stop-hunt" ]; }

save_logs() {  # $1: label
  for n in $NODES; do
    ssh -o BatchMode=yes "$n" 'docker logs spark-ds41f 2>&1' >"$OUT/engine-$1-$n.log" 2>&1
  done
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
    ssh -o BatchMode=yes "$n" 'docker run --rm --entrypoint rm -v ~/projects/spark-ds41f/cache:/cache spark-ds41f:1209 -rf /cache/nanwatch'
  done
}

boot() {  # $1: profile, $2: label
  say "start $2"
  (cd "$REPO" && bin/spark --cluster-config "$1" cluster start --replace --apply) >"$OUT/start-$2.log" 2>&1
  local code=$?
  say "start ($2) exit $code; alive=$(alive && echo yes || echo no)"
  return $code
}

finish_arm() {  # flush, collect and save the arm's logs
  alive && flush
  say "arm $(basename "$OUT"): watch events $(collect); quarantines in the engine log: $(quarantines)"
  save_logs final
}

restore() {
  say "restoring production"
  [ -n "${RUN_PID:-}" ] && kill "$RUN_PID" 2>/dev/null
  [ "$OUT" != "$ROOT" ] && [ -z "${ARM_DONE:-}" ] && finish_arm
  (cd "$REPO" && git fetch -q origin && git checkout -q --detach origin/main \
     && bin/spark --cluster-config config/cluster.json cluster sync --apply) >"$ROOT/restore-sync.log" 2>&1
  say "production sync exit $?"
  touch "$LAB/stop-beat"
  (cd "$REPO" && python3 scripts/lab.py window close) >"$ROOT/restore-close.log" 2>&1
  say "window close exit $?"
}
trap restore EXIT

say "drive3: window $WINDOW, arms $*, at $(cd "$REPO" && git rev-parse HEAD)"
for spec in "$@"; do
  IFS=: read -r PROFILE RUNS EVENT_RUNS <<<"$spec"
  OUT=$ROOT/$(basename "$PROFILE" .json)
  mkdir -p "$OUT"
  ARM_DONE=
  wipe
  boot "$PROFILE" b1 || exit 1
  event_runs=0
  seen=0
  for i in $(seq 1 "$RUNS"); do
    if requested; then say "cluster requested or stop-hunt; ending"; exit 0; fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then say "cap reached; ending"; exit 0; fi
    label="hunt-$i"
    if ! alive; then
      say "engine not answering before $label; saving logs and restarting"
      save_logs "dead-before-$label"
      boot "$PROFILE" "restart-before-$label" || exit 1
    fi
    say "ripal $(basename "$OUT") $label"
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
      [ "$event_runs" -ge "$EVENT_RUNS" ] && { say "$EVENT_RUNS runs with events; next arm"; break; }
    fi
  done
  finish_arm
  ARM_DONE=1
done
say "all arms done"
