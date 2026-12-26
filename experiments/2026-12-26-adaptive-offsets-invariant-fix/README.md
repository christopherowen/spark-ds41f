# Experiment record: adaptive_offsets logits-row/query-range invariant fix

- **Base:** candidate-90 r10k experiment tree (`experiments/2026-12-24-candidate-90/`), branch `tp2-direct-copy-drafts-cap` (mitigation commit `2e84a99df` already present).
- **One variable:** the per-request bonus clamp in `adaptive_offsets` (`packages/spark_ds41/spark_ds41/sampling/tilelang_inputs.py`): `nb = min(bonus, non_draft)` replaces `bonus` in the cu-range computation (4 use sites). Nothing else in the serving path changed.
- **Fix commit:** `e7f7100fa`. **Regression test commit:** `0cd517869`. **Re-lock commit:** `0269c764e` (upstream tree identifiers only; no source change).

## Fault condition (proven in-container)

`adaptive_offsets` builds per request:

- `cu_num_logits` range = `capacities + bonus`
- `query_start_loc` range = `capacities + non_draft`

Invariant required by the fused greedy commit kernel: `qsl_range >= cu_range`, i.e. `non_draft >= bonus`. When a decoding request is scheduled with `non_draft = 0` and `bonus = 1`, the cu range exceeds the qsl range by one row and the first logits row lands in the previous request's query territory; the fused kernel then commits from the wrong row at temperature 0.

## Runs (all kept, including unfavorable)

### In-container fuzz of `adaptive_offsets` (script `invariant_fuzz.py`, run inside the candidate-90 r10k image)

Matrix: capacities x non_draft x bonus, including `non_draft = 0` fault cases and normal cases.

| Build | Violations (cu_range > qsl_range) |
|---|---|
| Pre-fix (installed file) | 4/12 |
| Post-fix (fix bind-mounted) | 0/12 |

Non-violating cases (`non_draft >= 1`) produce byte-identical cu/qsl before and after the fix.

### Mechanical wrong-row repro (script `mapping_repro.py`, same image)

- Consistent (cu, qsl): fused greedy commit kernel exact on all cases (even/uneven draft counts).
- Inconsistent pair (cu=[0,6,10] vs qsl=[0,4,10]): `logits_indices` contains negative/out-of-range rows ([-2,-1,0,1,2,3,6,7,8,9]) and commits are wrong — the wrong-row signature reproduced mechanically.

### Regression test (`packages/spark_ds41/tests/v1/worker/test_adaptive_offsets_invariant.py`)

| Build | Result |
|---|---|
| Without fix | FAIL — `AssertionError: caps=[3, 5] non_draft=[0, 0] bonus=1 req=0: cu_range=4 > qsl_range=3 (cu=[0, 4, 10] qsl=[0, 3, 8])` |
| With fix | PASS (all cases; normal case asserted unchanged) |

### Live verification on the 2-node pair, ORIGINAL previously-failing config

Profile: candidate-90 tp2-direct 262k/4 with all four failing knobs at their original values (dynamic 7/5 drafts, row_cost 0.1, single-req scale 1.25, copy_drafts_max_drafts 23). Image built from the fix tree; launched on both nodes.

Exact commands (client side, against the serving endpoint):

```
python3 scripts/batch_invariance_gate.py http://127.0.0.1:8000 --scenarios plain_nothink --repeats 10 --mismatch-dir <dir>   # x5
python3 scripts/batch_invariance_gate.py http://127.0.0.1:8000 --mismatch-dir <dir>                                          # full 7-scenario gate
```

| Run | Result |
|---|---|
| Fast repro x1 | PASS, 0 mismatches |
| Fast repro x2 | PASS, 0 mismatches |
| Fast repro x3 | PASS, 0 mismatches |
| Fast repro x4 | PASS, 0 mismatches |
| Fast repro x5 | PASS, 0 mismatches |
| Full 7-scenario gate | 1120 batch comparisons, **1 mismatch** (see below); 112 solo pairs, 0 solo mismatches |

Full-gate per-scenario results (batch mismatches / solo mismatches, 160 comparisons and 16 solo pairs per scenario):

| Scenario | Result |
|---|---|
| plain_nothink (originally failing) | 0 / 0 — clean |
| plain_nothink_logprobs | **1 / 0** — see open follow-up |
| plain_think | 0 / 0 |
| json_nothink | 0 / 0 |
| json_think | 0 / 0 |
| mixed_sampled | 0 / 0 |
| shared_prefix | 0 / 0 |

Pre-fix reference on the same config: candidate profile FAIL (full gate + fast repro, see `experiments/2026-12-25-tp2-direct-copy-drafts-cap/README.md`).

## Unfavorable / inconclusive runs (kept for honesty)

- Three instrumented debug-engine runs on the original config passed the fast repro even WITHOUT the fix (the failure is probabilistic; a fresh engine passed once pre-fix as well). The debug instrumentation could not observe cu/qsl inconsistency directly (STEP lines lack query_start_loc; PAIRMISMATCH consumes the same gathered states on both sides), so those runs neither confirm nor refute the trigger path.
- The exact scheduler path producing a `non_draft = 0` schedule under the four-knob combination was not caught in the act. Suspected contributors: copy-placeholder widen/resize and draft-depth truncation near generation limits. The fix does not depend on identifying that path — it enforces the invariant for every schedule.
- **Open follow-up (full disclosure):** the full gate recorded one solo-vs-batch mismatch in `plain_nothink_logprobs` (`math_02`, repeat 8, token 566: solo `'\n'`-terminated token vs batch with an extra newline; top-logprob margin at the diff 0.107 nats — a near-tie; sequences re-converge immediately after; 1/160 batch comparisons, 0 solo mismatches). This signature differs from the fixed wrong-row bug (~1.07 nats margin, skipped token). The scenario passed 160/160 in earlier pre-fix testing, but the failure mode is probabilistic and the fix is byte-identical in normal scheduling cases, so whether this near-tie flip pre-exists the fix is undetermined. Recorded here as an open follow-up, not claimed as fixed or pre-existing.

## Exact commands for the in-container checks

```
# find installed module path inside the image
docker run --rm --entrypoint bash <image> -c 'find /usr/local/lib -name tilelang_inputs.py -path *spark_ds41*'
# run a script with the fix bind-mounted over the installed file
docker run --rm --gpus all --ipc=host \
  -v <worktree>/packages/spark_ds41/spark_ds41/sampling/tilelang_inputs.py:<installed-path>:ro \
  -v <script-dir>:/dbg:ro --entrypoint python3 <image> /dbg/invariant_fuzz.py
# regression test, without and with the fix bind-mounted
docker run --rm --gpus all --ipc=host -v <script-dir>:/dbg:ro --entrypoint python3 <image> /dbg/test_adaptive_offsets_invariant.py
docker run --rm --gpus all --ipc=host \
  -v <worktree>/packages/spark_ds41/spark_ds41/sampling/tilelang_inputs.py:<installed-path>:ro \
  -v <script-dir>:/dbg:ro --entrypoint python3 <image> /dbg/test_adaptive_offsets_invariant.py
```
