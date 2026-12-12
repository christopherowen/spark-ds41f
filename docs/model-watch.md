# Detecting an API outage

Every shape uses the existing steady memory guard to detect a stopped
rank. When a running container exits unexpectedly, the guard writes its
exit code to the journal at error priority and fails even for code zero.
Coordinated stop and replacement disarm the guard before stopping ranks.
There is no new background service, request hook or periodic HTTP traffic.

```sh
journalctl -t spark-memguard -p err
bin/spark --cluster-config config/cluster.json status
```

This catches the reported clean exit. An unresponsive API inside a still
running container or a failed host needs an independent availability check.
No notification destination or automatic rank restart is configured.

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

## One coordinated recovery

Only after an operator confirms an unexpected exit, obtain approval to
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
