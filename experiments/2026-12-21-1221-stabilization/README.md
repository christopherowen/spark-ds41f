# 1221 stabilization

This is an unmeasured candidate based on the 1221 release tag. The original profiles, recorded suites, release artifacts and upstream series stay frozen. Use the profiles in this directory for the candidate. A build from the promoted lock would omit patches 0045 and 0046.

Start with the [patch test plan](test-plan.md). It separates the functional checks, the TP2 containment comparison and the TP4 recovery decision. The shared-experts stream change is a separate candidate.

## Changes shared by the profiles

- Mixed greedy lite and sampled requests pass the computed per-slot mask directly to the verifier. Only eligible greedy lite slots use relaxed acceptance.
- Expert offload raises the Disk-Engram row deadline to at least 60 seconds. The host ID deadline and the transport watchdog remain separate.
- Deferred display allocations can fall back to ordinary storage on allocation-time ENOMEM after a successful probe. Required, non-deferred allocations and other driver errors still fail.
- The adaptive verification and acceptance rings each own their GPU copy source until the corresponding host copy completes. Pipeline-parallel confidence delivery uses the same slot ownership for request resets.
- Multi-rank dynamic DSpark uses the TP leader's sampled counts to choose draft depth. This adds one aligned broadcast per observed dynamic batch. The fixed-depth arm skips it. The broadcast leaves sampler outputs unchanged.
- The priority scheduler records image evictions under the current request. The remote queue sets heartbeat options before binding and connecting. One monitor follows each remote reader from before connection. A cancellation socket wakes indefinite receives on shutdown.

The two-boot comparisons isolate the tuning controls below. The shared correctness changes are a group. A comparison to the released image cannot assign a timing change to one of them.

## Profiles

| File | Shape | Change to isolate |
| --- | --- | --- |
| candidate.json | TP4 ring | Shared fixes with shipped tuning |
| candidate-dev.json | TP4 ring | Same control with the engine grid RPC enabled for isolated benchmarking |
| tp4-priority.json | TP4 ring | Exercise priority encoder eviction under patch 0045 |
| pp2-tp2-ring.json | Two pipeline stages, two ranks each | Exercise stage-to-stage confidence delivery and slot reset |
| tp4-l2.json | TP4 ring | Raise the prefetch and persisting-L2 reset boundary from 64 to 256 rows |
| tp4-collectives.json | TP4 ring | Use ordinary SparkNet reductions for attention and feed-forward output instead of the fused producers |
| tp4-c1.json | TP4 ring | Restore the calibrated Dinkelbach threshold on eligible single-request DSpark steps |
| tp4-sp.json | TP4 ring | Raise the unbanded sequence-parallel MoE slice from 4,096 to 16,384 tokens |
| tp2-direct.json | TP2 direct | Preserve the shipped dynamic five/seven draft configuration with shared observations |
| tp2-five.json | TP2 direct | Hold the draft count at five |
| tp1.json | TP1 | Check offload deadlines and deferred display allocation |

The two TP4 decode hypotheses are independent. Admissions above 64 rows can reset persisting L2. Fused RoCE can change producer and consumer timing. Smaller batches also regressed. Neither hypothesis alone explains all reported shapes. The C1 threshold and the unbanded prefill slice have separate workloads. No change to Disk-Engram reader routing or completion handling is included.

## Local inspection

The linked worktree started without site maps. A temporary copy of the owner's map contained obsolete GID entries. Configuration inspection used temporary copies with those entries omitted. The original site files stayed unchanged. The following commands describe the checks after normalization.

```sh
arm=experiments/2026-12-21-1221-stabilization
bin/spark doctor
for profile in candidate tp4-l2 tp4-collectives tp4-c1 tp4-sp tp2-direct tp2-five tp1
do
    bin/spark --cluster-config "$arm/$profile.json" doctor
done
git apply --numstat "$arm"/vllm/*.patch
git diff --check spark-ds41f-1221
```

All eight original profile checks completed. The three additional test profiles above still need the host preflight in the test plan. The TP4 release sets the collective limit to 16 MiB and the doctor expects 2 MiB. The fixed TP2 arm changes the launch arguments. The settings remain visible for review. Python syntax, JSON syntax, patch structure and source context were inspected locally. No GPU work, release tests, benchmarks or memory measurements have run on this branch.

## Pending validation on a published revision

The package digest and patch-set fingerprint are derived from source. The vLLM patch head, tree and image label are deliberately empty until a fresh series application. First resolve those fields on an authorized build host, then record the resulting experiment lock, manifest and sibling profiles together before using a new image. Recompute the lock after any package or patch change.

```sh
arm=experiments/2026-12-21-1221-stabilization
bin/spark --cluster-config "$arm/candidate.json" build prepare --lock
bin/spark --cluster-config "$arm/candidate.json" build check
python3 -m unittest discover -s tests -p "test_*.py"
```

Follow the [release procedure](../../docs/release-benchmark.md) for a clean, published revision, a shared image on all ranks and a reserved test window. Run the package release tests, including vision timeouts, mixed verification, scheduling, deferred compaction, blocked headless shutdown, segment early exit, DSpark and confidence rings. The thinking-mode checks preserve 1221's explicit-mode precedence and invalid-input handling across the prompt and reply parser. Preserve failures and memory observations in the experiment record. An exit from a failed test bundle or an incomplete, mismatched or worse comparison now propagates to the job.

For TP2, replay long contexts past the reported failure range with both draft profiles. Include greedy, sampled, lite and mixed requests, stock and ultra traffic, prefix reuse, copy drafts, slot reuse and prefill transitions. Switched TP2 needs separate evidence. Compare per-rank accepted counts, selected depth, graph width, first bad row and collective sequence. Check answer quality and watchdogs. Treat five drafts as containment until the dynamic path passes repeated boots.

For TP4, `gate-tp4.json` exercises both determinism modes on the serving profile. Then `qualify-tp4.json` uses the benchmark-only `candidate-dev.json` for two starts and four suites against immutable 1221 receipts. The engine grid requires the dev RPC. See the [test plan](test-plan.md) for the separate clean reboot requirement, measurement controls and acceptance criteria.

A pass against 1221 alone cannot establish recovery. Compare the same two boots with the earlier TP4 reference used in release qualification. The following commands read existing measurements only.

```sh
run=1221-stabilization-tp4-r1
status=0
for suffix in "" -single-stream -sampled -c32
do
    python3 scripts/sonar_table.py "$run$suffix" control \
        "manifests/suites/2026-12-09-spark-ds41f-1209-tp4$suffix" control-again || status=1
done
exit "$status"
```

The table command checks run identity, distinct starts on each rank, complete suite evidence and headline verdicts. Recorded references may omit the large model text. The candidate must retain its model output. Use `--report-only` for exploratory tables. The release gate still requires the separate quality and functional checks.
