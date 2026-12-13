# Standalone RoCE probe compatibility and lifecycle

## Scope and identity

Correctness and maintenance fix for `scripts/probe_collectives.py`. The variable
is the standalone probe's adapter/lifecycle handling; serving kernels, arithmetic,
image, dispatch thresholds and production `SPARKNET_ROCE_HOST_WAKE=1` are unchanged.
This does not propose a runtime promotion or a performance improvement.

- Submission base: `84f5a6092ffbad80125a11b8dd3639eaa3de914f`.
- Hardware run base: released `spark-ds41f-1209`, commit
  `dd8841721b1d2f1eab130fed662d130ac3878d9c`, plus this probe change.
- Tested probe Git blob: `d3ff63f9c6caf13b78adf2f998628cca24712dd7`.
  The submitted probe is byte-for-byte identical to the hardware-tested file.
- Four NVIDIA DGX Sparks, GB10, aarch64, switchless neighbor ring, both physical
  ports and four HCA lanes per rank.
- Host kernel `7.0.0-1027-nvidia-64k`, 65,536-byte pages; NVIDIA `580.196.07`;
  locally signed manual memory-saver module with Secure Boot enabled.
- Same release image content across ranks. Canonical ordered-layer/config hash
  is in `results.json`; Docker storage IDs differ across storage backends.

The hardware runs used a downstream profile carrying site-specific host,
management and API integration. Its TP4 compute/transport settings remained the
released recipe's settings. Current upstream main was used for submission-time
CPU checks only; it was not deployed to the serving cluster.

## Trigger and changes

The release image exposes `CudaCommunicator.roce_ar_comm`. The probe instead
looks for `sparknet_ar_comm`, so it refuses a working one-shot transport before
testing payloads.

Correcting that lookup exposes the next standalone-only failure: event-driven
host proxies can remain parked while the probe waits for CUDA completion. Wake
the proxies after enqueueing work and before device/event synchronization, as a
standalone caller has no model-runner lifecycle to do this for it.

After payload success, TP/DCP can borrow the same Torch process groups. Calling
both model-parallel destruction and world destruction raises an invalid-group
error on this stack. Barrier on the CPU group, close the RoCE adapter, and let
world cleanup destroy registered groups once. Emit the final `passed` record
after cleanup so a cleanup failure cannot produce a successful receipt.

## Commands and limits

The actual node addresses, node aliases and private host paths are omitted.
The rendering invocation was:

```sh
bin/spark --cluster-config "$SITE_PROFILE" topology probe "$NODE" --master-port 29999
```

The four rendered Docker commands were run concurrently, with the probe's
optional `--numerics` appended, then repeated in four new containers after the
first group had exited. Here "cold group" means fresh containers/process groups;
existing JIT caches were retained. The renderer supplied the selected ring/HCA/subnet map,
a 12 GiB limit per container, and a read-only probe bind at `/probe.py`. The exact
inner invocation, with rank and control address substituted, was:

```sh
timeout --signal=TERM --kill-after=10s 600s \
  python3 /probe.py --rank "$RANK" --world-size 4 \
  --master-addr "$CONTROL_ADDRESS" --master-port 29999 --numerics
```

`RANK` ranges from 0 through 3. Review the rendered commands before executing;
these are model-free GPU qualification containers and require an idle reserved
group. Site values must be supplied locally. These parameterized commands are
not a claim that private launch arguments are included verbatim.

## Run history, including failures

| Run | Change from preceding relevant state | Result |
| --- | --- | --- |
| Original four-rank probe | Released script | All four ranks exited 1: missing adapter lookup. |
| Corrected adapter lookup | `sparknet_ar_comm` to `roce_ar_comm` only | All four ranks failed the first BF16 verification with CUDA 719 / Xid 43. No second group launched. |
| Instrumented original host-wake mode | CPU-safe proxy failure/counter inspection only | All ranks timed out at sequence 3 after two posted proxy operations. Earlier network writes completed; this did not establish a driver fault. |
| Polling control | `SPARKNET_ROCE_HOST_WAKE=0` only; same payloads | All four ranks completed payload/graph/numerical work; exit remained nonzero from duplicate process-group cleanup. This setting was not promoted. |
| Explicit wake control | Original host-wake mode plus wake before waits | All four ranks completed payload/graph/numerical work; same cleanup-only invalid-group error remained. |
| Corrected lifecycle, cold group 1 | Explicit wakes plus single world-group cleanup, success after cleanup | Four of four exited 0 and reported `oneshot-ring4`, world size 4, matching ranks and real proxy payload on all four lanes. |
| Corrected lifecycle, cold group 2 | Four fresh containers; same source/image/config | Four of four exited 0 with the same correctness, graph and payload checks. |

The final groups each recorded 20 correctness cases per rank, four graph replays
per case, eight numerical diagnostic rows and 177 posted proxy operations.
`results.json` contains all eight rank results with check rows and numerical
differences. The FP32-order numerical comparison is diagnostic, not a new
bit-identity assertion about BF16 reduction order.

No container OOM was observed in the successful qualification. A model-serving
startup later encountered the already reported process-prepare dtype error
([#1395](https://github.com/christopherowen/spark-ds41f/issues/1395)); the existing
thread retry completed. That compiler path is not changed by this patch.

The model-free runs preceded a later site-only repair of an original link's MTU
persistence. Subsequent native serving and normal boots were retested with all
ring interfaces at MTU 9000; the additional record is in
`driver-qualification.json`. The initial model-free groups are not presented as
post-repair reruns.

## Submission-time validation

On the current upstream base with only this probe patch:

```sh
python3 -m unittest discover -s tests -p test_probe_collectives.py
python3 -m unittest discover -s tests -p test_profile_probe.py
python3 -m unittest discover -s tests -p test_topology.py
bin/spark --shape tp3-triangle doctor
git diff --check
```

Results: 3 packed-shape tests, 1 profile-probe test and 27 topology tests passed;
offline doctor reported `configuration OK`; diff whitespace check passed.
The ignored node map used for offline doctor was the public example map.
Initial topology attempts in the sparse checkout failed because historical JSON
fixtures and referenced patch series were absent (six errors, then three errors,
then two failures/one error on two attempts). Materializing those public
dependencies resolved them without changing production code or tests.

These CPU tests check existing shape/rendering contracts; the direct lifecycle
qualification is the two recorded four-rank hardware groups. No additional GPU
run, live restart, image build or deployment was performed for submission.

## Driver qualification limits and privacy

`driver-qualification.json` records bounded serving/reboot results on the same
driver/kernel combination, plus actual per-lane transmit/receive deltas during
synthetic inference after the MTU repair. Lane indices are local enumeration
positions, not a site map. It does not claim automatic installer support, a full
upstream release-quality suite, a one-million-token stress test or a performance
gain. Stock kernels and their original modules were retained.

Receipts are generated from an explicit field allowlist. They omit node names,
addresses, GIDs, routes, host paths, boot IDs, certificate fingerprints, API
configuration, credentials and private deployment commit IDs. Original detailed
logs and unsuccessful runs remain private; no user prompt content is included.
