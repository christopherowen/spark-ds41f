# tp2-direct copy-drafts cap: temperature-0 batch invariance on candidate-90

Base commit: `fe70416bd23ec2e011f0282c9daf23e41f9195f3` (`exp/2026-12-25-candidate-90-r10h` head, candidate-90 r10k).
Shape: `tp2-direct`, 2 nodes direct-cabled, DeepSeek-V4.1-Flash-1214, image `spark-ds41f:exp-candidate-90-r10k`.
Site shape: 262,144 context, 4 sequences, 8192 max batched tokens, 3.0 GiB KV (the site's production shape; the candidate profile natively resolves to 1,048,576 / 8).

## One variable

`speculative.copy_drafts_max_drafts`: 23 (candidate profile, inherited from `releases/spark-ds41f-1221`) vs 15 (this folder's profile, matching the promoted production config). Everything else identical to the candidate profile plus the site's 262k/4 sizing.

## Symptom

The temperature-0 batch-invariance gate fails on the candidate profile: solo-vs-solo and solo-vs-batch divergences on one prompt (`math_02`) in the `plain_nothink` scenario, beginning mid-generation (~token 259; the two runs are byte-identical up to the divergence). The full 7-scenario gate shows 10 batch + 1 solo mismatches of 1120 comparisons; the promoted production config passes the same gate 0/1120. The failure is probabilistic: repeated runs of the same failing config show 2–10 mismatches.

## Commands

```
bin/spark --cluster-config <profile> cluster start --replace --apply
python3 scripts/batch_invariance_gate.py http://127.0.0.1:8000 --scenarios plain_nothink --repeats 10
python3 scripts/batch_invariance_gate.py http://127.0.0.1:8000 --repeats 10   # full 7-scenario gate
```

All runs below used the fast repro unless noted. Each config was booted fresh (`cluster stop` + `start --replace --apply`) before its run.

## Runs (all runs kept, including unfavorable)

Speculative knobs listed as (drafts, row_cost, single-req scale, copy_drafts cap, dead_rows_tau). "dyn7" = dynamic draft depth 7/5 (`drafts: 7`, `usual_drafts: 5`); "fixed5" = `drafts: 5`.

| # | Config | Result |
|---|--------|--------|
| 1 | promoted production (fixed5, 0.12, 1.0, 15, 0.3), full 7-scenario gate | PASS, 0/1120, `identical: true` |
| 2 | candidate profile (dyn7, 0.1, 1.25, 23, 0.25), full 7-scenario gate | FAIL, 10 batch + 1 solo, all `math_02`/`plain_nothink` |
| 3 | candidate image, all-production speculative params (fixed5, 0.12, 1.0, 15, 0.3) | PASS, 0 |
| 4 | dyn7 + production params (0.12, 1.0, 15, 0.3) | PASS, 0 |
| 5 | fixed5 + candidate params (0.1, 1.25, 23, 0.25) | PASS, 0 |
| 6 | candidate profile (dyn7, 0.1, 1.25, 23, 0.25) — control re-run | FAIL, 2, `math_02` |
| 7 | dyn7 + scale 1.25 only (0.12, 1.25, 15, 0.3) | PASS, 0 |
| 8 | dyn7 + row_cost 0.1 only (0.1, 1.0, 15, 0.3) | PASS, 0 |
| 9 | dyn7 + copy_drafts 23 only (0.12, 1.0, 23, 0.3) | PASS, 0 |
| 10 | leave-one-out: dyn7 + 0.1 + 1.25 + 0.25, copy_drafts 15 | PASS, 0 |
| 11 | leave-one-out: dyn7 + 0.1 + 23 + 0.25, scale 1.0 | PASS, 0 |
| 12 | leave-one-out: dyn7 + 1.25 + 23 + 0.25, row_cost 0.12 | PASS, 0 |
| 13 | leave-one-out: dyn7 + 0.1 + 1.25 + 23, tau 0.3 (control: `dead_rows_tau` is logged as no longer used) | FAIL — reproduces, confirming the repro detects the failure and tau is not involved |
| 14–18 | this folder's profile (dyn7, 0.1, 1.25, **15**, 0.25), 5 repeated repro runs on one boot | PASS ×5, 0 mismatches each, `identical: true` (18:45–19:05, one engine boot) |

Trigger: the failure requires dyn7 × row_cost 0.1 × scale 1.25 × copy_drafts 23 simultaneously; removing any one restores invariance. `dead_rows_tau` is exonerated (the manager logs it as no longer used; run 13 reproduces the failure with it reset).

## Kernel-level check (head exonerated)

With the real `head.weight` (129280 × 5120) loaded from the checkpoint and `prepare_packed_head`, `project_head_greedy_pairs` was compared across verification batch shapes (1, 5, 7, 17, 28, 64, 128, 129 rows) and compositions for 16 near-tie rows: 0 shape flips, and the pairs always match the exact `project_head` path's argmax. The greedy head kernels are not the source; the divergence enters upstream of the head (verification batch shape → TP2 forward numerics).

## Hypothesis

The adaptive verification budget is history-dependent (learned acceptance estimator, draft-depth escalation in `scheduler/draft_depth.py`, copy/splice proposals gated on confidence estimates in `sampling/tilelang_copy.py`). Under the four-knob combination the copy drafter's lookahead becomes `max(copy_drafts_max_drafts, num_draft_steps)` = 23 while DSpark drafts 5–7, so verification batch shapes swing run-to-run; the TP2 forward pass's numerics then flip near-tie logits, violating the design contract that drafts change the speed, never the text. The promoted config never enters this regime (fixed 5 drafts, cap 15, scale 1.0, row_cost 0.12).

## Memory observations

Boots under the fail-closed guards: lowest startup MemAvailable ~10–17 GiB per node across runs; bench quick on the candidate profile: min MemAvailable 10.76 / 12.67 GiB, swap growth 0.0 GiB, no thermal slowdown. No guard trips in any run.

## Conclusion

Capping `copy_drafts_max_drafts` at 15 restores temperature-0 batch invariance on tp2-direct at the site shape with no rebuild (config-only), validated by repeated gate runs. A code-level follow-up should make temperature-0 speculation deterministic (fixed trained block, full verification, no copy/splice for greedy requests) so the invariance does not depend on configuration.
