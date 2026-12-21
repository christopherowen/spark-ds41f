# Testing the 1221 stabilization patches

**Status — planned, no candidate measurements.** Base `spark-ds41f-1221` (`4167330a5ed`). Patch set through `7e7756401b4` on `feat/1221-stabilization`. Record the final locked commit and image digest for each run. Keep all work local until publication is authorized. This plan neither reserves the cluster nor authorizes deployment.

## Decisions and order

| Order | Question | Evidence needed to proceed |
| --- | --- | --- |
| 1 | Can the tooling detect a bad release? | Linux unit suite, known-bad 1221 table replay, injected failures and a valid repeat pair |
| 2 | Is the intended code in the image? | All 46 vLLM patches applied to the pinned base, matching labels, full release bundle and named tests passing |
| 3 | Can the candidate serve correctly? | TP4 determinism, mixed selectors, strict JSON, tools, priority scheduling, and isolated worker shutdown |
| 4 | Are the changed distributed paths safe? | TP2 fixed versus dynamic draft replay, TP1 offload, and two-stage pipeline confidence checks |
| 5 | Is TP4 ready to replace 1221? | Two matching boots against archived 1221 and 1209, plus separate release qualification on the final image |

**Time budget.** The [release procedure](../../docs/release-benchmark.md#suites) estimates 45–50 minutes for the release bundle, about 10 minutes for determinism and 119 minutes per TP4 suite set (60 + 6 + 18 + 35). Reserve about four hours of measurement per two-boot TP4 comparison. Builds, boots, cooldown, functional replays, other shapes and restoration need additional time. Stop early on a failed prerequisite.

The control includes the shared correctness fixes and the shipped tuning. The other experiment's shared-expert stream change and Disk-Engram reader routing are **absent**. First assess this branch for correctness and new losses against 1221. If the stream fix qualifies independently, test a separately locked integration build with exactly that additional runtime change. Repeat the correctness checks and timings on the integration build. Never pool its results with the control or count a stream-only boot as an integration boot.

## 1. Check the branch and the failure paths

Use an idle Linux DGX or Spaceport build host, a task-specific checkout of the published revision and the site's existing ignored configuration. Check space first. Follow the [cluster window rules](../../AGENTS.md#shared-cluster-windows) before any GPU work. Leave another holder's reservation and measured nodes alone. Each serving operation, topology change, cache clear and reboot needs its own applicable authorization. Record the previous revision, shape and digest for restoration.

Run from the repository root. Start a fresh checkout for the lock step. Inspect and preserve its changes to the experiment manifest, lock and sibling labels. A blank vLLM tree is a blocker for image validation. Use the resulting clean published revision for all subsequent steps.

```sh
set -eu
arm=experiments/2026-12-21-1221-stabilization
bin/spark --cluster-config "$arm/candidate.json" build prepare --only vllm --lock
git diff --check spark-ds41f-1221
git diff --stat
```

On the locked revision, record the output of the following commands. Investigate the 16 MiB TP4 collective limit versus the 2 MiB doctor expectation, confirm the shipped value against the selected shape and verify that any launch argument differences match the intended profiles. Keep every warning in the record.

```sh
set -eu
arm=experiments/2026-12-21-1221-stabilization
git diff --check spark-ds41f-1221 HEAD
bin/spark doctor
for profile in candidate candidate-dev tp4-priority tp4-l2 tp4-collectives tp4-c1 tp4-sp tp2-direct tp2-five tp1 pp2-tp2-ring
do
    bin/spark --cluster-config "$arm/$profile.json" doctor
done
python3 -m unittest discover -s tests -p 'test_*.py'
bin/spark --cluster-config "$arm/candidate.json" build prepare
bin/spark --cluster-config "$arm/candidate.json" build check
python3 scripts/lab.py run "$arm/gate-tp4.json" --dry-run
python3 scripts/lab.py run "$arm/qualify-tp4.json" --dry-run
```

Check the actual dry-run output for unresolved paths, invalid arguments and missing prerequisites. A dry run is a plan only. The original clean-tree test suite and the following negative controls must agree.

| Tooling change | Check | Pass condition |
| --- | --- | --- |
| Comparison, `6d8917544d4` | [Qualification tests](../../tests/test_qualification.py), [candidate CLI](../../tests/test_candidate_cli.py). Replay the four archived 1221 TP4 tables. In scratch fixtures change one of image digest, label, commit, rank, profile or start time. Drop a receipt, duplicate a directory, truncate a verdict or supply only one boot. | All **13** historical worse rows remain visible. Malformed, incomplete, duplicate, mixed and worse results fail. A valid pair passes. Same folder basenames retain separate counts. Keep all four tables after a failure. |
| Queue status, `8f89c8c938e` | [Lab tests](../../tests/test_lab.py). Exercise two identical failures, two different verdicts, a missing bundle, a zero-pass summary and a successful control. | Every bad case returns failure to the caller. A completed all-pass set returns success. |
| Profiles, `e1e8cf63030` | [Recipe tests](../../tests/test_recipe.py). Diff resolved profiles against their parent and verify the four experimental switches, five-draft override, priority flag and dev RPC. Inspect the [cabling note](../../docs/switchless-topology.md#four-serving-nodes-on-a-five-spark-ring) against the original report. | Only intended fields change. Direct four-node defaults and the promoted release files stay unchanged. |

## 2. Build once and test the image

Use the prepared `src/vllm` directory printed under the build root for this candidate. Confirm its base, patch head and tree against [the experiment lock](upstreams.lock.json). Inspect final `core.py` for the retained empty-queue guard, `scheduler.py` for `request.request_id` and `shm_broadcast.py` for socket setup before connection. Plan the build with `bin/spark --cluster-config "$arm/candidate.json" build image`. Build once in the authorized window and verify the immutable digest and source labels before distributing it.

```sh
set -eu
arm=experiments/2026-12-21-1221-stabilization
: "${VLLM_TREE:?Set to the fresh prepared src/vllm directory}"
base=f07ca06331e194be6b7ef56504f38a0f258535ee
label=1221-stabilization-r1
image=spark-ds41f:exp-1221-stabilization-r1
python3 scripts/release_tests.py check "$VLLM_TREE" "$base" HEAD
python3 scripts/release_tests.py gate "$VLLM_TREE" HEAD "$arm/release-tests-gate-manifest.json"
python3 scripts/release_tests.py bundle "$arm/release-tests-gate-manifest.json" "$image" "$arm/bundles/release-tests" "$label"
```

Use a new label and image tag for each rebuild. Run the generated bundle as a [lab kernel job](../../docs/release-benchmark.md#1-release-tests) on the candidate image. Require zero unclassified files, zero failures or errors, a positive pass count and per-test receipts. Review skips by ID. A skipped target case leaves that path unverified. Keep the complete JUnit and `results.jsonl`, including unfavorable runs.

### Patch checklist

Test files below are relative to [the package test directory](../../packages/spark_ds41/tests). Run the entire bundle. Check the named cases individually so a green aggregate cannot hide a missing test.

| Path and change | Cases to check | Required result |
| --- | --- | --- |
| Mixed lite verification, `9a4a54ae8d1` | `test_lite.py`, coupled verification with the real model-state type. Reverse the slot mapping and exercise single and mixed temperatures. | No missing sync method. The per-slot mask follows request identity. Only eligible greedy lite rows get relaxed acceptance. |
| Disk-Engram and display fallback, same commit | `models/test_deepseek_v4_1_engram.py`, `v1/worker/test_display_carveout.py`. Cover offload on and off, a timeout above 60 s, successful probe followed by ENOMEM, failed driver calls, and compaction retry. | Only offload raises the row timeout to at least 60 s. Required non-deferred allocations and required non-ENOMEM faults still fail. Deferred ENOMEM falls back safely, preserving weights. |
| Copy lifetimes and dynamic depths, `ded53137192` | `v1/spec_decode/test_adaptive_verification.py`, `v1/worker/test_dspark_greedy_markov.py`. Delay the copy stream, overwrite the source immediately, wrap each ring repeatedly and recycle a request slot with a pending copy. | Consumers see the saved generation. Reset slots inherit no stale observations. Both ranks use the leader counts while the original sampler outputs remain unchanged. |
| Encoder eviction, `0045` | `v1/core/test_scheduler_ds41_seams.py`, first running request and a later request after another ID was assigned. Force eviction before allocation, then rollback. | No unbound or stale ID. The correct request owns the eviction and restored cache references. |
| Remote queue, `0046` and `7a70114bdb8` | `v1/worker/test_headless_watchdog.py`. Test loopback XPUB/SUB, options before bind/connect, buffered messages, idle timeout, blocked receive, reconnect inside grace, persistent disconnect, clean shutdown and local queues. | Exactly one monitor per remote reader. Shutdown wakes an indefinite receive. A short disconnect recovers. A persistent orphan fires once after grace. Use disposable test processes for faults. |
| Restored coverage, `7a70114bdb8` | `models/test_engram_vision_timeout.py`, `v1/worker/test_late_admission.py`, `parser/test_deepseek_v41_structural_closers.py`. | Pause, sync and resume in the correct order, resume on error, real hangs still time out. Segment wake and early exit each signal correctly. Explicit chat/thinking overrides aliases, invalid modes fail and prompt and reply parsing agree. |
| Existing #1440 protection | `v1/engine/test_late_admission_sink.py`. Run both values of late admission with a drained queue and with a prior batch pending. | The empty queue samples immediately. The pending queue defers correctly. Grammar accepts exactly the emitted tokens and excludes the rejected draft. |
| Optional tuning, `e1e8cf63030` | `models/test_deepseek_v4_1_l2_schedule.py`, `models/test_deepseek_v4_1_sp_prefill.py`, `v1/spec_decode/test_adaptive_verification.py` and the TP4 comparisons below. | Activation and fallback match the configured boundaries. Confirm actual kernel dispatch as well as parsed settings. |

The bundle covers the existing automated cases. Collect separate evidence for any additional cases in this table, particularly real asynchronous reuse, reconnect within grace and rollback after a second request.

## 3. Prove serving correctness before timing

Run [gate-tp4.json](gate-tp4.json) in a dedicated TP4 ring window on the ordinary serving profile. Submit it separately from timing. Before any authorized apply, review the coordinated plan's live state, shape, profile and restoration target. Use [the lab workflow](../../docs/lab.md#runs) with a fresh run ID. Require successful evidence receipts for both `determinism` and `greedy`. Each must include all six scenarios with zero differences. Compare both sets of reference and long-prompt hashes with the same-checkpoint 1221 records. If these hashes are unavailable, check 256/256 greedy outputs using the [release model procedure](../../docs/release-benchmark.md#2-determinism-gate). Self-consistency alone cannot establish release parity.

| Workload | Exercise | Accept when |
| --- | --- | --- |
| #1469 mixed selectors | Run lite at T=0 with stock at T=0.7, swap arrival order, then add weightless and ultra. Repeat after cancellation, slot recycling and prefix hits. Verify the requests actually share a verification step. | No EngineCore failure or mask leak. Greedy text matches isolated requests with the same selector. Check seeded sampled repeats in isolation and per-request settings in mixed traffic. |
| #1440 / #1463 | Send one strict JSON-schema request to an idle engine and then two overlapping requests with sink rejection active. Require a key and restrict its value to an enum. Exercise both queue paths. | Complete responses validate against the schema, no empty pop or leaked provisional token, and a subsequent ordinary request completes. |
| #1467 priority | Use [tp4-priority.json](tp4-priority.json). Replay the [reported case](https://github.com/christopherowen/spark-ds41f/issues/1467) with 60 distinct 896 × 896 PNGs and one output token. Repeat beside a second request. Also check default scheduling. | Confirm nonempty encoder eviction in the running loop and correct request ownership. A response without eviction leaves the fault untested. Check a follow-up request and cache accounting. |
| Parser, tools and long prefill | Run the explicit mode cases from the checklist, streamed nested JSON tools, and a short arrival during a segmented 131K prefill. Cancel another long prefill before its wake layer. | No orphaned waits, missing or double wakeups, leaked reasoning or malformed tool payloads. Normal decode continues. |

Run the tool gate against the confirmed test endpoint on its own. Require a zero exit and a passing gate at every listed temperature. Preserve the JSON and exit status for each model.

```sh
set -eu
: "${BASE_URL:?Set to the approved candidate API base ending in /v1}"
: "${OUT:?Set to a new private evidence directory}"
mkdir -p "$OUT"
python3 scripts/tool_gate.py --base "$BASE_URL" --models deepseek-v4.1-flash \
    --temperatures 0.0,0.3,1.0 --out "$OUT/stock.json"
python3 scripts/tool_gate.py --base "$BASE_URL" --models deepseek-v4.1-flash-weightless \
    --temperatures 0.3,1.0 --out "$OUT/weightless.json"
```

## 4. Exercise each affected topology

Use a separate, authorized window and matching node map for each shape. Do not mix ranks or reuse a TP4 qualification as evidence for another shape. Use identical prompt fixtures, seeds and arrival schedules across comparison arms. Record request IDs, prompt hashes and actual token lengths. Keep traces separate from timed runs.

### TP2 direct — highest-risk replay

1. Compare [fixed five](tp2-five.json) and [dynamic five/seven](tp2-direct.json) on the same image. Use two starts per profile, reversing the order on the second pass. Keep the copy-draft limit, storage, transport and model constant. Confirm the effective depth policy from both ranks.
2. Start with stock, one request, lite disabled. Use a short known-answer retrieval control and prompts at 96K, 100K, 110K and 128K tokens spanning the [reported failure range](https://forums.developer.nvidia.com/t/new-deepseek-4-1-flash-recipe/384438/382). Move the unique answer between the beginning and end. Repeat with ultra, prefix reuse, long continuation, then interleave short greedy and sampled traffic at 1, 4, 5 and 8 requests. Exercise the transition across the four-request widening limit.
3. Force the threshold case in an isolated test double. Give the leader counts `[6, 6]` and its peer `[6, 5]` over two eligible observations. Both must use the leader history after the copy delay. Reverse the histories. Check the original local sampler counts remain untouched. On live ranks require observed 5 → 7 → 5 transitions, repeated ring wraps, cancellations and slot reuse. The fixed arm must remain at five and skip the additional broadcast.
4. Save per-rank step, slot generation, pre-broadcast counts, consumed counts, chosen depth, graph width, collective sequence, first invalid row, reader phase and timeout. Distinguish the GPU row wait from host-ID and transport timeouts. Investigate any pre-broadcast mismatch. Disagreement in consumed counts or depth after synchronization, an incorrect answer, corruption, a hang or an Xid blocks acceptance. A clean fixed arm with a failing dynamic arm supports containment only. If both fail, investigate the earliest divergence outside dynamic selection. Repeat separately on switched hardware before claiming switched coverage.

### TP1 and pipeline parallelism

- **[TP1](tp1.json)** — Check warm and cold weight loading, resident and offloaded rows, display fallback after compaction, and one long prompt followed by a short request. Verify the effective deadline and measured memory headroom. Inject allocation failures only in fixtures. A real stuck reader must still trip its watchdog.
- **[PP2 × TP2](pp2-tp2-ring.json)** — Interleave prefill, decode, aborts and immediate slot reuse on both stages. Force overlapping confidence copies in a diagnostic run. Compare applied confidence generations and selected draft budgets across stages with a synchronized reference. A stale confidence or an untested stage leaves this path unqualified.

Record cold and repeat starts for each measured profile. Keep the priority, pipeline and TP1 results in their own records.

## 5. Decide TP4 recovery

**Check the stream mechanism separately.** On the control and any integration build, compare a settled decode batch with one 20–24 token replacement request joining it at C8, C16 and C32. In diagnostic runs, bracket the reported 103-row boundary with mixed eager steps at 102, 103 and 104 rows. Verify actual and padded rows, allocation bytes and allocator settings. Count distinct shared-expert streams on each rank and trace device allocations, frees and step latencies. Check for one shared stream per device in the integration build and whether the stalls disappear. If the boundary is never exercised or the trace cannot explain the stall, mark the mechanism unverified. Keep profiling off during the timed suites.

Use [qualify-tp4.json](qualify-tp4.json) for two starts of the **same** [benchmark profile](candidate-dev.json). Only this isolated profile enables the engine grid RPC. The lab starts containers twice. For release sign-off, also follow the [clean host reboot, cold-cache and cooldown procedure](../../docs/release-benchmark.md#9-release-qualification-final-benchmarking) and retain boot IDs. Distinct container timestamps alone do not prove host reboots.

Use the existing Sonar suites unchanged, one complete set per boot. Record model text and reuse the first candidate boot's corpus on the second. For each boot, preserve the full request tables, startup memory, free-memory lows, clocks, temperature and time to ready. Require identical commit, image content, labels, ranks and profile hash and distinct starts on every rank. Never benchmark a released build again.

Compare with both recorded TP4 ring references. The lab checks 1221. The [second comparison command](README.md#pending-validation-on-a-published-revision) reads the same candidate receipts against 1209. Use 1209 for performance only because the checkpoint changed. The table shows recorded window throughput in tokens/s as a scale check. Use the paired and full-window Sonar verdicts and uncertainty for the decision.

| Workload | [1221](../../manifests/suites/2026-12-21-spark-ds41f-1221-tp4) | [1209](../../manifests/suites/2026-12-09-spark-ds41f-1209-tp4) |
| --- | ---: | ---: |
| Greedy C1 / C8 / C16 | 90.05 / 198.58 / 242.66 | 90.06 / 215.10 / 282.14 |
| Greedy C24 / C32 | 265.52 / 288.60 | 330.81 / 375.52 |
| Sampled C1 / C8 / C16 / C32 | 85.89 / 194.47 / 235.90 / 283.77 | 88.51 / 210.99 / 277.28 / 370.57 |

**Preservation.** No worse headline verdict versus 1221. Review the model identity, engine grid, 32K–1M prefill, Poisson goodput, replacement TTFT and 131K stall tails separately. Inspect both boots. Hold a repeatable adverse tail change or a conflicting result for investigation even if the table passes.

**Recovery.** Require no worse decode verdict versus 1209 across all listed loads, with the C8–C32 losses recovered versus 1221. Inspect steps/s and output tokens/step to explain any remaining difference. A control that preserves 1221 but retains the original losses can advance to an integration experiment only. A quick C32 screen alone cannot qualify a release.

**Only if a gap remains**, try one control at a time against the same locked control with separate run IDs, two starts each and the same suite definitions. For suites with a grid step, extend that specific arm with only the dev RPC as in `candidate-dev.json`. Check that the intended path executed before attributing an effect.

| Arm | First measurement | Path to confirm |
| --- | --- | --- |
| [L2](tp4-l2.json) | C8/C32, burst versus one 20–24 token replacement during steady decode | Eager rows around 64/65 and 256/257, prefetch and persisting-L2 resets |
| [Collectives](tp4-collectives.json) | C8/C16/C32, then grid | Ordinary SparkNet reductions replace fused attention and FFN producers. Inspect waits on all ranks. |
| [C1](tp4-c1.json) | Greedy and sampled single stream | Calibrated threshold on eligible DSpark rows only. Include lite and copy-draft exclusions. |
| [SP](tp4-sp.json) | Long prefill and decode stalls | Actual unbanded MoE slice count with 4,096 versus 16,384 tokens, output equality and memory floor |

## Stop, restore and record

- On corruption, a hung collective, orphaning, a watchdog or memory breach, stop the experiment, save the earliest failure and restore the whole prior serving group under the approved window procedure. Check readiness, rank identities and a known-answer request before releasing the hold. Never kill a serving rank to simulate a fault.
- Keep unsuccessful runs and skipped cases. For every run append the exact commands, commit, image digest, profile, boot IDs, suite and client hashes, per-rank memory and logs, verdict and private evidence paths to [results.json](results.json). Keep sensitive inputs, model text and bulky traces off Git. Record **pass**, **fail** or **unverified** per patch and shape in [decision.md](decision.md).
- A functional failure blocks timing for that candidate. A missing receipt, mismatched repeat or `--report-only` output cannot qualify it. Isolate a failing change in a new revision and repeat affected gates. Keep failed attempts separate. The final image still needs the repository's full [release checks](../../docs/release-benchmark.md#9-release-qualification-final-benchmarking), including the other served shapes, quality evaluations and owner acceptance.
