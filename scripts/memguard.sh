#!/usr/bin/env bash
set -euo pipefail

: "${CONTAINER_NAME:?CONTAINER_NAME is required}"
: "${THRESHOLD_GIB:?THRESHOLD_GIB is required}"
: "${INTERVAL:?INTERVAL is required}"
: "${MEMGUARD_PHASE:=steady}"
: "${WAIT_FOR_CONTAINER_SECONDS:=0}"
: "${MEMGUARD_WARN_GIB:=0}"
: "${READY_FILE:=}"
: "${MEMGUARD_EVIDENCE_DIR:=/var/log/spark-memguard}"
: "${MEMGUARD_PROC_DIR:=/proc}"
: "${MEMGUARD_MEMINFO_FILE:=$MEMGUARD_PROC_DIR/meminfo}"

if ! [[ "$THRESHOLD_GIB" =~ ^[1-9][0-9]*$ ]]; then
  echo "THRESHOLD_GIB must be a positive integer" >&2
  exit 2
fi
if ! [[ "$INTERVAL" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "$INTERVAL" =~ ^0+([.]0+)?$ ]]; then
  echo "INTERVAL must be a positive number" >&2
  exit 2
fi
if ! [[ "$WAIT_FOR_CONTAINER_SECONDS" =~ ^[0-9]+$ ]]; then
  echo "WAIT_FOR_CONTAINER_SECONDS must be a non-negative integer" >&2
  exit 2
fi
# The warn line only reports: it never delays or replaces the kill below THRESHOLD_GIB.
if ! [[ "$MEMGUARD_WARN_GIB" =~ ^[0-9]+$ ]]; then
  echo "MEMGUARD_WARN_GIB must be a non-negative integer" >&2
  exit 2
fi
if ((MEMGUARD_WARN_GIB > 0 && MEMGUARD_WARN_GIB <= THRESHOLD_GIB)); then
  echo "MEMGUARD_WARN_GIB must exceed THRESHOLD_GIB" >&2
  exit 2
fi

threshold_kib=$((THRESHOLD_GIB * 1024 * 1024))
warn_kib=$((MEMGUARD_WARN_GIB * 1024 * 1024))
deadline=$((SECONDS + WAIT_FOR_CONTAINER_SECONDS))
observed_running=false
ready=false
warned=false
previous_kib=
previous_at=
container_pid=
container_starttime=

# Read field 22 (starttime) from /proc/<pid>/stat with pure bash builtins (no forks).
read_pid_starttime() {
  local pid=$1 stat_line after_comm
  local -a fields
  pid_starttime=
  [[ -r "$MEMGUARD_PROC_DIR/$pid/stat" ]] || return 1
  IFS= read -r stat_line <"$MEMGUARD_PROC_DIR/$pid/stat" 2>/dev/null || return 1
  after_comm=${stat_line##*) }
  [[ "$after_comm" != "$stat_line" ]] || return 1
  read -r -a fields <<<"$after_comm"
  [[ -n "${fields[19]:-}" ]] || return 1
  pid_starttime=${fields[19]}
}

# What Docker says of the container; its arguments, if any, run the query.
inspect_container() {
  local out
  out=$("$@" docker inspect --format '{{.State.Running}} {{.State.Pid}}{{if not .State.Running}} {{.State.ExitCode}} {{.State.OOMKilled}} {{.State.FinishedAt}} {{.Image}}{{end}}' "$CONTAINER_NAME" 2>/dev/null) || return 1
  read -r running inspected_pid exit_code oom finished image_id <<<"$out"
}

# spark_ds41f/orphan_watch.py waits for this exact line before it stops the other ranks.
report_unexpected_exit() {
  local message
  message="unexpected exit of $CONTAINER_NAME during steady serving (container exit=${exit_code:-unknown})"
  message+=" oom=${oom:-unknown} finished=${finished:-unknown} image_id=${image_id:-unknown}"
  printf '%s\n' "$message" >&2
  logger -p daemon.err -t spark-memguard "$message" || true
}

# True while the container's main process, as last inspected, is alive.
main_process_alive() {
  [[ -n "$container_pid" ]] && read_pid_starttime "$container_pid" && [[ "$pid_starttime" == "$container_starttime" ]]
}

# A command that needs Docker or sudo gets five seconds, where `timeout` exists.
limited() {
  if command -v timeout >/dev/null; then
    timeout --kill-after=1 5 "$@"
  else
    "$@"
  fi
}

# End the container, or return 1. Docker can hang or refuse while the machine runs out of
# memory, so a try that fails is followed by a SIGKILL to the container's main process.
kill_container() {
  local try answer
  for try in 1 2 3; do
    if answer=$(limited docker kill --signal KILL "$CONTAINER_NAME" 2>&1); then
      return 0
    fi
    case "$answer" in
      *"No such container"* | *"is not running"*) return 0 ;;
    esac
    if main_process_alive; then
      limited sudo -n kill -KILL "$container_pid" >/dev/null 2>&1 || true
      sleep 0.2
      main_process_alive || return 0
    fi
  done
  return 1
}

# Every message is allowed to fail: a guard that cannot log still has to guard.
log() {
  logger -t spark-memguard "$@" || true
}

# Read MemAvailable (KiB) directly from /proc/meminfo with pure bash builtins (no forks).
read_mem_available_kib() {
  local key value rest
  available_kib=
  [[ -r "$MEMGUARD_MEMINFO_FILE" ]] || return 1
  while read -r key value rest; do
    if [[ "$key" == "MemAvailable:" ]]; then
      available_kib=$value
      return 0
    fi
  done <"$MEMGUARD_MEMINFO_FILE"
  return 0
}

# After a kill, what `docker rm -f` would otherwise destroy: the breach's meminfo, the
# largest host processes, the container's state and its log. Never delays the kill.
save_evidence() {
  local meminfo=$1 stamp dir
  umask 077
  stamp="${CONTAINER_NAME}-$(date -u +%Y%m%dT%H%M%SZ)"
  dir="$MEMGUARD_EVIDENCE_DIR/$stamp"
  if ! mkdir -p "$dir" 2>/dev/null; then
    dir="${XDG_STATE_HOME:-${HOME:-/tmp}/.local/state}/spark-memguard/$stamp"
    if ! mkdir -p "$dir" 2>/dev/null; then
      dir="${XDG_RUNTIME_DIR:-/tmp}/spark-memguard/$stamp"
      if ! mkdir -p "$dir" 2>/dev/null; then
        log "cannot create evidence directory for the kill of $CONTAINER_NAME"
        return 0
      fi
    fi
  fi
  printf '%s\n' "$meminfo" >"$dir/meminfo.txt" 2>/dev/null || true
  ps -eo pid,rss,vsz,comm --sort=-rss 2>/dev/null | head -n 25 >"$dir/ps-rss.txt" || true
  timeout 30 docker inspect --format '{{json .State}}' "$CONTAINER_NAME" >"$dir/inspect.json" 2>/dev/null || true
  timeout 60 docker logs --timestamps --tail 2000 "$CONTAINER_NAME" >"$dir/container.log" 2>&1 || true
  log "evidence for the kill of $CONTAINER_NAME: $dir"
}

# Kill first, then say why. The guard leaves only when the container is gone: otherwise it
# comes back here at the next sample. The reason follows, and the breach's meminfo, if any.
end_container() {
  local reason=$1 try
  if ! kill_container; then
    log "could not kill $CONTAINER_NAME, trying again: $reason"
    return 0
  fi
  log "$reason"
  # A steady engine this guard ended was lost like any other: the other ranks still run.
  if [[ "$MEMGUARD_PHASE" == "steady" ]]; then
    for ((try = 0; try < 20; try++)); do
      if inspect_container limited && [[ "$running" == "false" ]]; then
        report_unexpected_exit
        break
      fi
      sleep 0.5
    done
  fi
  if (($# > 1)); then
    save_evidence "$2"
  fi
  exit 1
}

while true; do
  inspectable=true
  running=
  if main_process_alive; then
    running=true
  else
    container_pid=
    container_starttime=
    inspected_pid=
    if ! inspect_container; then
      inspectable=false
      running=
    elif [[ "$running" == "true" && "$inspected_pid" =~ ^[1-9][0-9]*$ ]] && read_pid_starttime "$inspected_pid"; then
      container_pid=$inspected_pid
      container_starttime=$pid_starttime
    fi
  fi
  if [[ "$inspectable" == "false" && "$observed_running" == "true" ]]; then
    end_container "cannot inspect $CONTAINER_NAME after startup during $MEMGUARD_PHASE; failing closed"
    sleep "$INTERVAL"
    continue
  fi
  if [[ "$running" == "true" ]]; then
    observed_running=true
  elif [[ "$observed_running" == "true" ]]; then
    # Coordinated stop and replacement disarm the guard first. A live
    # steady guard observing a stopped rank means the service was lost,
    # even when the API server's shutdown path reported success.
    if [[ "$MEMGUARD_PHASE" == "steady" ]]; then
      report_unexpected_exit
      exit 1
    fi
    exit 0
  elif ((SECONDS >= deadline)); then
    log \
      "$CONTAINER_NAME did not start within ${WAIT_FOR_CONTAINER_SECONDS}s; leaving no unbounded watcher"
    exit 1
  fi

  available_kib=
  for ((read_try = 0; read_try < 3; read_try++)); do
    read_mem_available_kib || available_kib=
    if [[ -n "$available_kib" && "$available_kib" =~ ^[0-9]+$ ]]; then
      break
    fi
    if ((read_try < 2)); then
      sleep 0.05
    fi
  done
  if [[ -z "$available_kib" || ! "$available_kib" =~ ^[0-9]+$ ]]; then
    unreadable="cannot read MemAvailable during $MEMGUARD_PHASE; failing closed"
    if [[ "$running" == "true" ]]; then
      end_container "$unreadable"
      sleep "$INTERVAL"
      continue
    fi
    log "$unreadable"
    exit 1
  fi
  # The guard is a fixed line: the first sample below it ends the container.
  if ((available_kib < threshold_kib)); then
    breach="MemAvailable ${available_kib} KiB below ${threshold_kib} KiB (short by $((threshold_kib - available_kib)) KiB)"
    if ((warn_kib > 0)); then
      breach+="; warn line ${warn_kib} KiB"
    fi
    if [[ -n "$previous_kib" ]]; then
      breach+="; previous sample ${previous_kib} KiB $((SECONDS - previous_at))s earlier (down $((previous_kib - available_kib)) KiB)"
    fi
    # One interval can carry MemAvailable past both lines; say so rather than leave a
    # kill with no warning unexplained.
    if ((warn_kib > 0)) && [[ "$warned" == "false" ]]; then
      if [[ -n "$previous_kib" ]]; then
        breach+="; no warning: it fell from above the warn line to below the kill line between two samples"
      else
        breach+="; no warning: the first sample was below the kill line"
      fi
    fi
    if [[ "$running" == "true" ]]; then
      { meminfo=$(<"$MEMGUARD_MEMINFO_FILE"); } 2>/dev/null || meminfo=
      end_container "killing $CONTAINER_NAME during $MEMGUARD_PHASE: $breach" "$meminfo"
      sleep "$INTERVAL"
      continue
    fi
    log "refusing to wait for $CONTAINER_NAME during $MEMGUARD_PHASE: $breach"
    exit 1
  fi
  if ((warn_kib > 0 && available_kib < warn_kib)); then
    if [[ "$warned" == "false" ]]; then
      log \
        "low headroom on $CONTAINER_NAME during $MEMGUARD_PHASE: MemAvailable ${available_kib} KiB below the ${warn_kib} KiB warn line (kill line ${threshold_kib} KiB)"
      warned=true
    fi
  else
    warned=false
  fi
  previous_kib=$available_kib
  previous_at=$SECONDS

  if [[ "$ready" == "false" ]]; then
    if [[ -n "$READY_FILE" ]]; then
      : >"$READY_FILE"
    fi
    ready=true
  fi
  sleep "$INTERVAL"
done
