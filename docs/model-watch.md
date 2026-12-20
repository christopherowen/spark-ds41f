# Detecting an API outage

Every shape uses the existing steady memory guard to detect a stopped
rank. When a running container exits unexpectedly, the guard writes its
exit code, OOM flag, finish time and image ID to the journal at error
priority and fails even for code zero.
Coordinated stop and replacement disarm the guard before stopping ranks.
Ordinary serving adds no background service, request hook or periodic HTTP traffic.

```sh
journalctl -t spark-memguard -p err
bin/spark --cluster-config config/cluster.json status
```

This catches the reported clean exit. An unresponsive API inside a still
running container or a failed host needs an independent availability check.
No notification destination or automatic rank restart is configured.

## Reporting a failure

For a failed request on candidate-82 r15 or later, include the UTC time,
served model, API route, streaming mode and the error message. A numerical
fault includes an `incident=` value, the prefill or decode phase, the next
zero-based output position, the signal and row, and the number of tokens
scheduled for that request in the step. An error after streaming starts
can arrive in the stream. Discard the incomplete result.

An operator can match the incident to the head's EngineCore log. The
matching line also records the prompt length, batch size and type of the
first row. Replace the example incident with the one from the response.

```sh
docker logs spark-ds41f 2>&1 | grep -F 'incident=0123456789abcdef'
```

For a failed `bin/spark` command, copy the `spark report ` lines on stderr.
They identify the operation, time, exit status, checkout and, when available,
the configured image, source trees, topology and token limits. The profile
describes the intended deployment. Check `bin/spark status` for the actual
stopped image ID, exit code, OOM flag, finish time and guard state.
For a failed launch, include the affected rank and the first redacted error.
The rank reports list fixed signatures found in each log. A match can be a
secondary symptom. If a launch fails while setting dynamic shared memory,
include `dynamic_shared_bytes` and `kernel` when present. The byte count
is the requested size. A compiler failure can also include a key, target,
job index and worker count in the private log.

Keep raw logs, tracebacks, command lines, node maps and environment
variables private. They can contain credentials, prompts, outputs, request
IDs or site addresses. Failed starts save per-rank logs under
`results/private/failed-starts/` before rollback. Share a small synthetic
reproduction when possible. No reports are uploaded automatically.

## Release checks

The HTTP probe is off during ordinary serving. Run it from a host that
can reach the API during release testing. It checks the stock model
in the response from `/v1/models` independently of Docker's exit code.
A missing model, malformed JSON, HTTP error or timeout counts as a failure.
One success resets the consecutive count. Status transitions go to stdout.
A third consecutive failure exits 1. The optional state file is replaced
atomically. Monitor its timestamp as well as its status.

```sh
python3 -I spark_ds41f/model_watch.py --samples 1
python3 -I spark_ds41f/model_watch.py --url http://127.0.0.1:8000 --continuous --state "$HOME/.local/state/spark-model-watch/status.json"
```

## Stop surviving workers after a head crash

If rank zero exits nonzero, a headless worker can keep waiting for work and
holding memory ([#1417](https://github.com/christopherowen/spark-ds41f/issues/1417)).
On the configured head, use the launch profile to check the whole group.

```sh
bin/spark --cluster-config config/cluster.json cluster stop --orphaned
```

Read the head exit code, shape and list of surviving ranks. After approval
to stop those workers, repeat the command with `--apply`. Keep other lifecycle
operations paused until it finishes. The command stops workers by full
container ID, keeps all containers for inspection and never restarts the
service. Worker guards stay armed until they observe the exit, so their
journals can record the cleanup as an unexpected exit.

Each coordinated start now labels every rank with the same
`spark.launch-id`. Cleanup requires that ID, the same image ID, the
profile label and the expected command for each rank. It refuses older
unlabelled groups, missing or unreachable ranks, a local serving port
that does not refuse connections, automatic container restarts and
active reservations or pending requests on the head. A timeout alone
cannot establish that the head exited. For older launches, inspect
`bin/spark status` and review the ordinary full-group stop plan instead.

Apply checks the group again, takes a cleanup hold and verifies all ranks
have exited before releasing it. Each stop rechecks the head, target,
port and reservation. A new request blocks subsequent checks. It cannot
cancel a stop already in flight. If a stop or verification fails, inspect
all ranks under the retained hold. Resolve the partial stop with the
operator before releasing that hold. A new cleanup refuses an existing hold.

## Watch one healthy launch

To authorize cleanup in advance for a single launch, first review the plan
on the configured head as the site's SSH user. The head check compares
Linux boot IDs and user IDs, so an SSH alias can differ from the hostname.

```sh
bin/spark --cluster-config config/cluster.json cluster stop --watch-orphans
```

The plan returns immediately. With explicit approval to stop surviving
workers on a confirmed crash, repeat with `--apply`. This runs in the
foreground until that head container exits. Ctrl-C during the wait cancels
the watch. No lab lock or reservation is held during the wait. The command
never follows a replacement, restarts the model or installs a service.

The watcher requires a healthy API and a running group with matching launch
labels. It waits for the full head container ID through local Docker.
After each ten-second wait timeout it checks the model listing and queries
worker container identity over SSH. A failed check prints a warning. These
checks cannot detect every data-plane fault or prove an inference completes.

Only a nonzero exit can lead to cleanup. The head's original steady memory
guard must have logged the same unexpected exit in this boot's journal.
The watcher checks the guard invocation, phase, exit code, OOM flag, finish
time and image ID. It refuses to arm while the startup guard is still active.
It allows the steady guard's polling interval plus five seconds for that
evidence to appear. The serving port must refuse a local connection. It then
repeats the group and reservation checks before using the same worker cleanup
described above.

An intentional stop disarms the guard. A missing journal record, a guard
that kills its own container under memory pressure, a lost head host or
an unreachable worker requires operator investigation. Check
`bin/spark status` and the guard journal. A network timeout alone never
triggers cleanup.

## One coordinated recovery

Only after an operator confirms an unexpected zero exit, obtain approval to
restore the serving group. Use the clean production checkout on the head.
Check the request and hold files and the plan's live state, shape and
preflight. A retained container exited with code zero can also mean
intentional downtime. Confirm intent before applying.

```sh
python3 -m spark_ds41f.model_recovery --cluster-config config/cluster.json
python3 -m spark_ds41f.model_recovery --cluster-config config/cluster.json --apply
python3 -I spark_ds41f/model_watch.py --samples 1
```

Recovery requires the matching retained production container and image,
unchanged shape, a failed endpoint probe, no reservations and an unchanged
container ID across preflight. It takes a head reservation and runs one
coordinated start. A failed start or live doctor leaves the reservation
in place for the operator. Inspect the failure and recover the full group
under that reservation before releasing it. Missing containers, unknown
profiles, live processes and other exit states require manual investigation.
Never give the watcher a per-rank restart policy.
