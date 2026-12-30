# Local branch map

All branches start from candidate 92 at `180101ae333ce509baf7d058a40641c393ccdbad`. No candidate, release or production setting was changed. The revision column pins the measurement point. The control branch may have later documentation commits. Use the same [protocol](README.md) throughout.

| Local branch | Revision | Change | Compare with |
|---|---|---|---|
| `exp/2026-12-30-measure-storage-92` | `bf810793ee9` | Common measurement and service control | candidate `180101ae333` |
| `exp/2026-12-30-mapped-route-92` | `6ed61400e90` | Compute kernel for mapped route IDs at 5 and 6 rows | `bf810793ee9` |
| `exp/2026-12-30-read-timing-92` | `2c1659153e1` | Host route wait, first real submission, CQEs and copy ordering | diagnostic only |
| `fix/2026-12-30-short-expert-read-92` | `c70a601bd1d` | Reject partial reads before copying metadata or publishing a slot | `bf810793ee9` |
| `fix/2026-12-30-slot-loans-92` | `788580de878` | Retire cancelled reads before moving or lending slots | `bf810793ee9` |
| `exp/2026-12-30-storage-guards-92` | `0a40db46178` | Same two safeguards for both storage comparisons | interaction control |
| `exp/2026-12-30-reader-owner-92` | `8f781a922d8` | Give one thread ownership of the ring | `0a40db46178` |
| `exp/2026-12-30-reader-worker-92` | `7e5daf9547b` | Allow progress during independent resident expert work | `8f781a922d8` |
| `exp/2026-12-30-direct-w2-92` | `72de5aceb3e` | Read W2 tiles directly into registered host memory | `0a40db46178` |
| `exp/2026-12-30-direct-slots-92` | `4ca346903a3` | Add direct W13 when the destination is known | `72de5aceb3e` |
| `exp/2026-12-30-shared-timing-92` | `763bf7ae93f` | Split shared expert spans with mapped IDs, compact attention | diagnostic control |
| `exp/2026-12-30-shared-parallel-92` | `a2b78b6d003` | Change only short attention scheduling under the same probes | `763bf7ae93f` |
| `exp/2026-12-30-shared-window-92` | `3b592a93064` | Extend compact probes through first routed launch and inspect the next reader wait | diagnostic control |
| `exp/2026-12-30-shared-window-parallel-92` | `ebdd1d983e6` | Parallel attention with identical extended timing | `3b592a93064` |

The first four performance questions are route staging, timing of real storage submissions, independent storage progress and direct tile placement. The remaining arms distinguish safety changes, ownership costs and shared expert attribution. Use `git show REV:experiments/2026-12-30-storage-92/NAME.md` for the notes on a particular revision. The arm notes are `mapped-route`, `read-timing`, `short-expert-read`, `slot-loans`, `reader-worker`, `direct-slots` and `shared-timing`.

## Order and interpretation

1. Reproduce the two failure cases against the base using the focused tests on the fix branches. Run the guarded reader tests, prompt/scratch GPU tests and normal control before qualifying performance. Confirm waits and memory use at actual prompt loans.
2. Run the uninstrumented route comparison. On the separate timing arm use `python3 -B "$d/timing.py" "$OUT"` to distinguish a failed early-read attempt from a delayed submission and from a late observation of completion.
3. Compare the guarded reader to the owner, then the owner to the worker. Compare the worker to the guarded reader for net cost. A separate issuer that has no useful work may lose time. Count active windows, completions, refills, synchronous calls and joins. A worker only takes ownership while the serving thread submits resident kernels.
4. Compare the guarded reader to W2, then W2 to both roles. Repeat the full comparison after long prompts. The direct path uses locked host pages on TP1. CUDA metadata copies and pre-assignment staging remain. There is no dependency on a GPUDirect Storage driver.
5. The [shared expert review](review.md) and [boundary analysis](shared-cause.md) use earlier records. For the next attribution run use the two extended timing arms together. Their trace format differs from the original pair. See `git show 3b592a93064:experiments/2026-12-30-storage-92/shared-timing.md` for the measurement and interpretation. Run `python3 -B "$d/shared.py" "$COMPACT" "$PARALLEL"` on each matched pair in addition to the per-boot reducer. Keep diagnostic results out of throughput claims.

The worker and direct pairs each differ by one source setting. Within each attention pair the arms differ only in the short schedule and its regression test. The guarded control combines two independent fixes, with separate parent comparisons to make the cost of each visible. Any candidate for stacking needs a new, uninstrumented comparison against its immediate predecessor and the common control.

## Verification so far

Source review and configuration validation only. The first sparse checkout lacked referenced patch files and the default suite manifest. After including those tracked files, `bin/spark doctor` and `bin/spark --cluster-config experiments/2026-12-30-storage-92/tp1.json doctor` both reported configuration OK with temporary links to the repository's example ring4 and TP1 maps. The maps were removed after the checks. The original collector expected the prior r2 digest. The current collector checks the r7 receipt and inherited parent image before collecting.

All branch diffs were checked against the candidate, including the ownership and read-failure conflict in the native reader and both sets of regression tests. No external patch series or build lock changed. No compilation, test execution, live validation, memory sampling or timing run on these revisions yet. No ranking or speed credit.

The extended timing pair passed both offline configuration checks with the example maps, Python source parsing and Git whitespace checks. The schedule and its test match the original parallel arm byte for byte. The new reader and probes still need compilation, the tests in the experiment directory and device validation. The local analysis branch `exp/2026-12-30-shared-cause-92` contains the reducer and conclusions only.
