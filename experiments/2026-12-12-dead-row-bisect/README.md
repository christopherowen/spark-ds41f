# Separating host admission and device pruning

The original CPU results below used r12 at `eb21a75846a`. The current
profiles inherit r13 with estimator recovery. The hook checks the installed
manager against both known source hashes. Keep boot comparisons within a
single revision.

Base `88402e1699e583e80203453d9dc369e20e980316` on candidate-82. The
original TP3 triangle 4 KiB overlays used candidate-82-r12 (image revision
`473ae68a30d`, including the copy index fix). This is a follow-up to the
c78-r14 report. The reported checkout, exact commands and 43 question IDs
were unavailable. No GPQA results or live rank traces were collected here.

## Design

The interaction under test is the host survival threshold on stale
confidences crossed with the device cut on current confidences. Host
admission sets a total budget. Current scores redistribute it among requests.
Changing that budget can change shapes, scheduling and random draws even
if the conditional sampler is correct. The original TAU=0 comparison also
changes the calibrated single-request shortcut. Keep nominal tau at 0.2
in **every** arm to preserve that shortcut and the per-step threshold policy.
Keep adaptive verification, sampled block verification and copy cap 16
enabled, with GLP and looping unset and sink rejection off.

Only these profiles mount the diagnostic Python hook. It checks the installed
manager source hash, skips just the eligibility predicate when requested,
and suppresses the cut and corresponding capacity clamp when requested.
Device-off still records the proposed threshold when available. The hook
synchronizes the GPU to trace each sample, so timings cannot qualify a
performance change and the online cost estimates may respond to tracing.

## CPU results

512 synthetic batches per arm, 128 each at concurrency 8, 4, 2 and 1.
The installed manager handles admission and cut configuration. NumPy
models current-score allocation, pruning and one-hot sampling.

| Profile | Host filter | Device cut | Admitted | Verified | Pruned |
| --- | --- | --- | ---: | ---: | ---: |
| both | on | on | 4457 | 4024 | 433 |
| host | on | off | 4457 | 4457 | 0 |
| device | off | on | 4461 | 4025 | 436 |
| neither | off | off | 4461 | 4461 | 0 |

Only four single-request batches changed total budget with the host
switch. None at higher concurrency did in this fixture. For the first
stress batch per concurrency, 32,768 reference draws per request gave a
maximum per-request, per-position chi-squared statistic of 8.556 (screen
limit 36, minimum expected cell count 10). These trials check the reference
math. They cannot establish GPU distribution preservation or explain GPQA.
The same three fixture tests passed in the r13 image, and its 512-batch
screen reproduced all twelve entries in the count table. The first
stale snapshot alone does not exercise the starvation recovery.

For six colliding insertions, enumerating all 720 serial orders gave ten
possible retained sets under the old policy and one under the r12 cascade.
This demonstrates order sensitivity in the model. See the three-rank GPU
check below and the separate TP4 observations in
[copy path band](../2026-12-11-copy-path-band/README.md).

## Reproduction and run history

From the repository root, the isolated DGX CPU checks used the installed
published r12 image and a temporary copy of the committed diagnostic files.
No GPU was exposed. [Final console output](cpu.txt) includes the CPU-only
CUDA and extension import warnings.

```sh
bin/spark doctor
for arm in both host device neither; do
  bin/spark --cluster-config experiments/2026-12-12-dead-row-bisect/$arm.json doctor
done
git archive 350eb2cf085:experiments/2026-12-12-dead-row-bisect | ssh dgx1 'docker run --rm -i --cpus=2 --runtime=runc --network none --entrypoint sh sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -ec "mkdir /tmp/dead; cd /tmp/dead; tar xf -; echo \"import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()\" >sitecustomize.py; export PYTHONPATH=/tmp/dead:\$PYTHONPATH; python3 screen.py; python3 -m pytest -q test_controls.py --tb=short; cp spark_dead_probe.py zz_spark_dead_probe.pth /usr/local/lib/python3.14/dist-packages/; SPARK_DEAD_ARM=device python3 check_probe.py"'
git archive 350eb2cf085:experiments/2026-12-12-dead-row-bisect | ssh dgx1 'docker run --rm -i --cpus=2 --runtime=runc --network none --entrypoint sh sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -ec "mkdir /tmp/dead; cd /tmp/dead; tar xf -; echo \"import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()\" >sitecustomize.py; export PYTHONPATH=/tmp/dead:\$PYTHONPATH; python3 gpu_probe.py --compile-only"'
ssh dgx1 'docker run --rm -i --cpus=2 --runtime=runc --network none --entrypoint python3 sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -' <<'PY'
import vllm.tilelang_utils as tl
tl._ensure_tilelang_imported()
from spark_ds41.sampling.tilelang_inputs import assign_draft_budget_kernel as fn
fn.target={"kind":"cuda","arch":"sm_121a"}
print(fn(16,"int64").get_kernel_source()[-3700:])
PY
```

- Repeated CPU screens agreed. The initial proposed GPU fixture with
  stale copy confidence 0.86 filled the budget with copies and missed
  pruning. At 0.98 the CPU fixture admits [16,1,16,5,16,5,16,5] and
  retains [16,0,16,2,16,1,16,4]. Controls cover the zero-live case,
  an isolated host difference and the five-draft single-request shortcut.
  All three passed. Trace smoke tests also detected changed output,
  duplicate rank and missing data.
- Both offline compile passes built 16 SM121a specializations. The final
  key uses the runner's int64 index type. TileLang warned about thread
  synchronization in assign_draft_budget. Generated CUDA uses separate
  shared offsets for keys and admission flags and unconditional barriers
  between phases. The 128 slots fit one chunk at c8. No runtime race
  check was possible.
- All overlay doctors passed with expected drift for the selector, sampled
  verification, sink rejection and serving arguments. Resolved profiles
  matched after removing the selector. No serving changes, model memory
  measurements or throughput runs. The DGX head had 64 KiB pages and a
  separate investigation held the cluster. Spaceport access failed twice
  with the WireGuard container stopped.

## Three-rank checks on the reserved ring

The standalone CUDA probe ran with one GPU on each of three GB10 hosts
in the reserved ring. This left the serving shape unchanged. Communication
for this test used Gloo over the management network. The original
`ff4b83e0399` probe passed all four r12 arms, but switching only host
eligibility did not change admission. Revision `f85d280962b` adds a
zero-cost stress case with stale copy survival crossing 0.2 after 13
positions and an explicit `dead_rows_tau = 0` control. Zero cost removes
the utility penalty for the test. It is not a proposed production price.

| Case | Host | Device | Admitted | Live per request |
| --- | --- | --- | ---: | --- |
| Calibrated | on or off | on | 80 | 16,0,16,2,16,1,16,4 |
| Calibrated | on or off | off | 80 | 16,1,16,5,16,5,16,5 |
| Flat | on | on | 72 | 16,0,16,1,16,1,16,2 |
| Flat | on | off | 72 | 16,0,16,3,16,1,16,4 |
| Flat | off | on | 84 | 16,0,16,1,16,1,16,2 |
| Flat | off | off | 84 | 16,5,16,5,16,5,16,5 |
| Calibrated, tau zero | off | off | 80 | 16,1,16,5,16,5,16,5 |

The mixed 8-request batch uses 16-position copy proposals and five-position
DSpark proposals. The calibrated case consumes one stale snapshot. A
nonzero host budget does not guarantee useful live DSpark rows. Recovery
after a run of such steps is a separate assertion in
`test_adaptive_verification.py`.

To reproduce, select each pinned image and run this command concurrently
on the three reserved workers, setting the shared head address and the
per-worker rank and management interface from the site map. The original
r12 run used port 29481, the expanded r12 run 29482, and r13 used 29483.
Use a published Git archive to avoid changing the deployment checkout.

```sh
git archive "$REV":experiments/2026-12-12-dead-row-bisect | docker run --rm --init -i --pull=never \
  --network host --gpus all -e GLOO_SOCKET_IFNAME="$IFACE" -e HF_HUB_OFFLINE=1 \
  -w /tmp/probe --entrypoint sh "$IMAGE_ID" -ec '
tar xf -
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/probe:$PYTHONPATH"
timeout 400 torchrun --nnodes=3 --nproc-per-node=1 --node-rank="$2" \
  --master-addr="$1" --master-port="$3" gpu_probe.py' sh "$HEAD_IP" "$RANK" "$PORT"
```

On r12 and r13 the expanded check passed all nine cases in the table
(counting the separate host settings). Copy sources, choices, drafts
and committed IDs agreed across ranks. All 16,384 trials per request
per case matched physically shortened blocks in both count and committed
tokens, including NaNs past the cut. For a fixed three-token distribution
(one supported token per shard) the largest per-request, per-position
chi-squared statistic was 11.534 rounded up, below the screen limit of
36 for cells with expected counts of at least ten. The same seeds and
probabilities are used across arms. The shared maximum is not nine
independent results. The expanded run covers 1,179,648 request trials
per image.

This checks the sampled shard path on repetitive 49,152-token histories
with fixed logits. It cannot establish that the model produces identical
logits at different batch shapes or reproduce a GPQA score difference.
The subset, commands, prompts and seeds for the original 43-question
experiment were absent from the repository and available issue and PR
records. The 198-question evaluation is a different workload.

The r13 CPU check used `REV=e1a9784f59e` with the same archive input.
Use the image ID recorded in the [quality checks](../2026-12-12-c82-quality/README.md).

```sh
git archive "$REV":experiments/2026-12-12-dead-row-bisect | docker run --rm -i --pull=never \
  --cpus=2 --memory=6g --runtime=runc --network none -e VLLM_TARGET_DEVICE=cpu \
  -e CUDA_VISIBLE_DEVICES= -e HF_HUB_OFFLINE=1 -w /tmp/probe --entrypoint sh "$IMAGE_ID" -ec '
tar xf -
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/probe:$PYTHONPATH"
python3 -m pytest -q --disable-warnings --tb=short test_controls.py
python3 screen.py'
```

## Remaining end-to-end question

For live runs obtain the original subset, prompts, seeds and command first.
Use the normal coordinated deployment and restoration procedure with explicit
owner approval. Keep the 4 KiB topology, c8, temperature 1, top_p 1,
reasoning effort 100, max_tokens 131072, 43 questions and four epochs fixed.
Use two independent boots per arm, reversing arm order on the second pass.
Keep every run and pair answers by question and epoch, clustering uncertainty
by question. Report reasoning length and per-question flips alongside
accuracy. Separate steady c8 from lower concurrency during drain.

Collect one complete file per rank per boot from
`/cache/dead-row/<arm>/rank<rank>-<timestamp>.jsonl`. From this directory run
`python3 compare.py "$RANK0" "$RANK1" "$RANK2"` for each boot. Reject
incomplete or divergent traces before interpreting accuracy. Check sampled
shard path participation, thresholds, copy participation and counts.
Committed counts include the replacement or bonus. Verified counts are
live draft widths. Retain the logs with the boot identity and record peak
memory and any failures.
