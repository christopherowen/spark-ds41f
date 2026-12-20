# Surviving workers after a head exit

[Issue #1417](https://github.com/christopherowen/spark-ds41f/issues/1417).
The variable is the evidence used to stop workers. Does the decision
distinguish loss of one reader's connection from death of the publisher?
Initial base `73442c7a1f7fb9796f03ea9475d77c1ed109c88a`.
Review base `dd6a19ca66ce59058ee07036319e9833e24ae469`.

## Transport control

Run from this directory on an isolated host with the 1214 image already
present. The probe checks both source hashes and extracts the queue
definitions without GPU imports. It sends plain tuples over loopback.
The image was selected by immutable ID on each of four GB10 hosts.

```sh
image=$(docker image inspect --format '{{.Id}}' spark-ds41f:1214)
docker run --rm --pull=never --runtime=runc --network=none --read-only \
  --cap-drop=ALL --security-opt=no-new-privileges --pids-limit=64 \
  --memory=256m --cpus=1 --env NVIDIA_VISIBLE_DEVICES=void \
  --entrypoint python3 -i "$image" -I -B -u -c \
  'import signal,sys; signal.alarm(55); __file__="<stdin>"; exec(compile(sys.stdin.buffer.read(),__file__,"exec"))' < queue_probe.py
```

Raw receipts are indexed in [runs/](runs/README.md).

The four independent runs agreed (Python 3.14.10, PyZMQ 27.3.0,
libzmq 4.3.5). Each case delivered a message before and after an idle
interval longer than the one-second grace period.

| Case | Observed outcome on each host |
| --- | --- |
| Stock, publisher killed | Three readers still waiting at two seconds |
| Monitor, publisher killed | Three readers exited |
| Monitor, brief relay reset | Three readers received the next message |
| Monitor, one relay cut | One reader exited while the live publisher delivered to both others |

The stock observation is a lower bound. The reset had no payload in
flight. The first local monitor announced expiry but hung in teardown.
Closing its monitor socket fixed that failure. The corrected probe and
a later Linux replay passed. Source preparation initially missed the patch
hunks from a subdirectory. A separate isolated import found the base
package. Checking the explicit overlay files against both expected hashes
resolved the ambiguity.

## Cleanup controls

From the repository root with the example site and test requirements installed, run

```sh
python3 scripts/example_site.py
python3 tests/test_orphaned_workers.py
python3 -m unittest discover -s tests
```

The first four-host controller failed before launch due to a shadowed
Python module. The corrected controller exercised the cleanup function
with disposable CPU containers (128 MiB per rank), a transient user
guard, private hold paths and an SSH relay to per-container Unix sockets.
A loopback test API returned 503 for missing acknowledgements.
The controller allowed stops only for its own worker IDs.
This site-specific harness is separate from the portable tests above.

A mismatched launch prevented arming. One worker missed two messages
during an 18-second socket interruption and recovered without a stop.
A clean head exit and a deliberate exit 23 with a pending request left
three workers running. Exit 23 with matching guard evidence and no
conflict stopped the three workers. All four cgroups disappeared before
harness removal. The first successful run measured roughly 31.5 MiB
per worker including 4 MiB of shared memory in the last case.

Two added unit tests initially reproduced unsafe stops after a request
arrived under the cleanup hold or another listener reclaimed the port.
The revision checks both before each stop. These checks cannot cancel
remote commands already in flight. The final modules passed all 27
focused tests and the same three four-host cases on a second run.
The controller verified removal of all 13 disposable containers in each
successful run, including the worker used for the launch mismatch.

The probes support using disconnects for warnings. They do not establish
GPU or RoCE reclamation, lossless inference recovery or cleanup after
loss of the head host. No serving group was deliberately interrupted.
