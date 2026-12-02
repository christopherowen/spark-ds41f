# vLLM 0874: the confidence head declares its calibrate kernel at the configured draft depth (draft depths 2 and 3 could not start)

> **On this repository's series.** The patch is `vllm/0874-dspark-confidence-head-declares-the-configured-draft-depth.patch`,
> byte for byte the one the spark-eb1a site screened (fork `aotsukiqx/spark-ds41f`: `7b0916eb8`
> and `068b1ebcf` on `site/on-main`; `afafb278f` and `3e54fcba6` on `aotsukiqx/draft-depth-fix`),
> applied after 0873 on upstream main's candidate-77 series: `vllm/series` includes
> `experiments/2026-11-30-sched-yield/vllm/series`, so 746 patches. `bin/spark --cluster-config
> experiments/2026-12-01-draft-depth/tp4-switched.json build prepare --lock --only vllm` prepared
> the tree: patch head `825d3dd05b66`, tree `0fe18cfc5ee5`, recorded in `source.json`,
> `upstreams.lock.json` and the arm; its `confidence.py` is byte-identical to the site's overlay
> copy, `screen/confidence.py` (sha256 `16e13453e17f…`). The heads the text below names
> (`2a33371732dd`, tree `6d7406ee2492`, 747 patches) are the site's build, whose series carried
> its own collective cap (`0872` there) under 0873; the patch content is the same. The read-only
> investigation the text points at (`experiments/2026-12-01-draft-depth-registry/`) is on that
> fork, in Chinese, and is not part of this request; its cause is the first fact below.
> `tp4-switched.json` is this repository's arm (not built, not served here); `d2.json` and `d3.json`
> are the site's screening arms as they ran. The screen itself, which followed on the site, is
> `../2026-12-01-draft-depth-screen/`: depths 2 and 3 lose at every point; the depth stays 5.
>
> **Not in this pull request: the overlay copy and the screen.** `screen/confidence.py` and the
> screen (`experiments/2026-12-01-draft-depth-screen`, with its receipts) are on the fork's
> branch `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`. This request stacks on the 0873 record
> (`experiments/2026-11-30-sched-yield`) and carries this record, the patch with its
> `vllm/series`, and the arms as they ran. `d2.json` and `d3.json` extend the site's dev arm
> (`experiments/2026-11-29-site-on-main/tp4-switched-dev.json`, on the fork's `site/on-main` @
> `0a6839903`) and bind-mount
> `{checkout}/experiments/2026-12-01-draft-depth/screen/confidence.py`, so they resolve only from
> a checkout of that branch, which carries the overlay copy beside the record.

Status: **patch, tests and screening arms prepared; not built, not served, not screened.**
Base: `site/on-main` `ad1bfecd0c` (the 1129 stack with vLLM 0873 as merged, `5ef4e7967`'s tier
included). One variable: the draft depth the TileLang confidence head declares, read from the
engine's speculative config instead of the fixed 5. The screening arms then move
`num_speculative_tokens` 5 → 3 and 5 → 2.
Investigation: `experiments/2026-12-01-draft-depth-registry/README.md` (merged on
`site/on-main`, `2cc9b3d0f`), its plan B.

## The four facts the screening needs

1. **Cause.** `TileLangConfidenceHead.declare_kernels()` (patch 0814) called
   `declare(self.hidden_size, self.markov_rank)` whose `steps` defaults to 5, so only
   `dspark_confidence_calibrate_kernel(5120, 256, 5)` was ever declared, while the kernel
   compiles `steps` in and the acceptance estimator sizes its intercepts with
   `num_speculative_tokens`. At depth 2 or 3 the first draft asks for `(5120, 256, k)` on the
   frozen registry and raises `KernelNotPreparedError` (depth 1:
   `experiments/2026-11-30-step-attribution/receipts/failed-starts-v2-20261130T124708Z/spark-eb1a.log.txt`
   on fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`,
   `tilelang/jit/__init__.py:868`). Every other depth-keyed declaration (block verification,
   adaptive offsets, draft budget, CopyDrafter) already takes the config's value.
2. **Fix.** `_configured_steps()` returns
   `get_current_vllm_config_or_none().speculative_config.num_speculative_tokens`, 5 outside an
   engine; `declare_kernels()` passes it. `declare(hidden, rank, steps=5)` is unchanged, so
   the kernel tests keep their explicit depth. **Depth 5 declares exactly the same two calls as
   before**: production behaviour does not change. `vllm/models/deepseek_v4_1/tilelang/confidence.py`
   +11 −1, plus one new test file.
3. **Tree.** vLLM 0001..0874 on local-inference-lab/vllm `19f2c20e`: patch head
   `2a33371732dd3cd98f6ddb4220d72fb793e54800`, tree
   `6d7406ee24928d42b0e422c3fed697e6dd49d379`, 747 patches, patchset sha256
   `a9e76bf8b15603257337ed1f86bb0d3e2b9482cba04d3eb65811c3742fd41d9b` (`bin/spark --cluster-config
   experiments/2026-12-01-draft-depth/tp4-switched.json build prepare --lock --only vllm` on
   this Mac, 2m14s), on top of 0873 as merged in `5ef4e7967`: head `35b1ad3d02b2`, tree
   `b9cad3fe7a7d`. `git apply --check` of 0874 on a detached worktree of `35b1ad3d02b2` is
   clean. (`git am` reports one blank line at EOF while applying 0873's test hunk; 0874's patch
   is `git diff --check` clean.)
4. **Screening needs no image.** `screen/confidence.py` (fork `aotsukiqx/upstream-pkg-tilelang`
   @ `b9f0aa349`; not in this pull request) is the locked tree's file, byte for byte (`cmp`
   clean), sha256
   `16e13453e17fcce5b5e251abc625b050ea0ac6d173ee0360ffdbb046da723f41`. `d2.json` and `d3.json`
   bind-mount it over the 1129 image's copy and set `set.speculative.num_speculative_tokens`.
   Promotion needs an image (`spark-ds41f:draft-depth-1`, `tp4-switched.json`).

## Files

| File | What |
| --- | --- |
| `vllm/0874-dspark-confidence-head-declares-the-configured-draft-depth.patch` | the patch; its message carries the variable, the evidence and "depth 5 unchanged" |
| `vllm/series` | `include ../../2026-11-30-sched-yield/vllm/series`, then 0874 |
| `upstreams.lock.json`, `source.json` | copies of the sched-yield arm's, pointed at this series; heads written by `build prepare --lock` |
| `tp4-switched.json` | the image arm (to build at promotion) |
| `screen/confidence.py` | the patched file, for the bind mount (not in this pull request: fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`) |
| `d2.json`, `d3.json` | the screening arms on the production image |

## Tests (this Mac, CPU, no GPU)

Tree `.work/build/vllm-19f2c20ed4d6-a6ec7f13/src/vllm` (patch head `2a33371732dd`), venv per the
skill `spark-ds41f-local-vllm-scheduler-tests` (`.work/venvu` in this checkout, rebuilt on the
conda `vllm` env's torch 2.7.0), plus two local shim directories: `.work/shim`
(`sitecustomize.py`) and `.work/shim-tl` with a stub `tilelang` (`jit` returns the function,
`PassConfigKey` names exist). TileLang has no macOS wheel and the declaration tests read only
the registry's keys. The shims live in `.work/`, never in the repository.

```
PYTHONPATH=$PWD/../../../../shim:$PWD/../../../../shim-tl:$PWD VLLM_PLATFORM=cpu ../../../../venvu/bin/python -m pytest -q -p no:cacheprovider \
  tests/kernels/test_deepseek_v41_tilelang_confidence_declare.py \
  tests/v1/core/test_aligned_prefill_chunks.py tests/v1/core/test_prefill_yield.py
44 passed, 2 warnings in 5.52s
```

`tests/kernels/test_deepseek_v41_tilelang_confidence_declare.py` (new, 6 tests): the head
declares `(HIDDEN, RANK, k)` at depths 2, 3 and 5 under `set_current_vllm_config`; outside an
engine it declares 5; at depth 5 the head's declarations equal `declare(HIDDEN, RANK)`'s,
item for item (pins "no change at depth 5"); `declare(HIDDEN, RANK, 3)` keeps its explicit
depth. The 38 scheduler tests are 0873's two files as merged in `5ef4e7967`
(`test_aligned_prefill_chunks.py` 8, `test_prefill_yield.py` 30; 28 before the tier), unchanged
and still passing.

The tests bite: with `confidence.py` taken from 0873's head `35b1ad3d02b2`, the depth 2 and 3
tests fail (`(5120, 256, 5)` declared where `(5120, 256, 2)` / `(5120, 256, 3)` is wanted; 2
failed, 4 passed) and the other four pass.

Not runnable here: `tests/kernels/test_deepseek_v41_tilelang_confidence.py` (module-level
`pytest.skip` off SM120), `tests/models/test_deepseek_v4_1_prepare.py` (5 of 7 pass; two need
`tilelang.prepare`) and `tests/v1/worker/test_prepare_kernels.py` (imports `tilelang.PassConfigKey`
at collection). They run in a side container on the site, before or in the window.

`bin/spark doctor`: `d2.json` and `d3.json` "configuration OK with 1 warning" (qualified
config drift for tp4-switched: serve_args differ from the qualified profile, which is the
depth and the mount); `tp4-switched.json` "configuration OK". `git diff --check` clean in
the repository and on the patch.

## The arms, rendered

`bin/spark --cluster-config experiments/2026-12-01-draft-depth/d3.json render spark-eb1a`,
word-diffed against the dev arm (`experiments/2026-11-29-site-on-main/tp4-switched-dev.json`, on
the fork's `site/on-main` @ `0a6839903`), differs only in:

```
> --volume /home/colin/nvmodels/spark-ds41f/experiments/2026-12-01-draft-depth/screen/confidence.py:/opt/spark-ds41f/candidate/vllm/vllm/models/deepseek_v4_1/tilelang/confidence.py:ro
< '{"method":"dspark","num_speculative_tokens":5,…}'
> '{"method":"dspark","num_speculative_tokens":3,…}'
```

`d2.json` against `d3.json`: the depth key only. Both carry the base's
`{checkout}/cache:/cache:rw` (`set.container.mounts` replaces the list) and the image
`spark-ds41f:onmain-c77-1`, the 1129 digest. The image puts `/opt/spark-ds41f/candidate/vllm`
first on `PYTHONPATH`; the mount path is the one `screen-1129.json` uses for `scheduler.py`
under the same root, and `docs/lab.md` "Kernel-lab bundles" names the same overlay root.
[INFERENCE] the path inside the image was not inspected (no node access): the first boot's
log shows the patched file if `KernelNotPreparedError` is gone.

## Screening plan (window, about 90 minutes)

Through `scripts/lab.py` under a hold on dgx1; bundle-publish this branch, record the mounted
file's sha256 in `results/private/lab/overlays-<run>.txt`, then:

- **Arms**: `d3.json` and `d2.json`, two boots each (first boot ≈ 2–2.5 min: the prepare-index
  digest hashes the patched `confidence.py`, so every call re-elaborates once, plus the depth's
  own kernels compile, 1 calibrate + about 17 step kernels; second boot ≈ 80–90 s).
- **Runs per boot**: c16 k=16 (`k16.jsonl`), c8 k=8 (`k8.jsonl`), single-stream c1
  (`config/suites/single-stream.json`); Sonar `closed`, temperature 0, 256 output tokens,
  new salt, warm-up 30 s, window 180 s, GPU < 60 °C. Record step ms, tok/step,
  accepted/verified by position, TTFT, lowest MemAvailable.
- **Control**: the dev arm's recorded runs, not rerun
  (`experiments/2026-11-30-step-scaling/README.md:50-61`, fork `aotsukiqx/upstream-pkg-tilelang`
  @ `b9f0aa349`; `experiments/2026-11-29-site-on-main/README.md:189`, on the fork's
  `site/on-main` @ `0a6839903`). No-speculation floor V1: c16 k16 70.5 ms / 226 tok/s,
  c16 k1 29.2 ms.
- **Expected** (position survival 0.715/0.385/0.191/0.096/0.054; depth 3 keeps 2.291/2.441 =
  93.9 % of tokens per step, depth 2 keeps 2.100/2.441 = 86.0 %):

| Run | Control step / tok·stream⁻¹·step⁻¹ / tok/s | Depth 3 expected tok/step | Depth 3 break-even step | Depth 2 expected | Depth 2 break-even step |
| --- | --- | ---: | ---: | ---: | ---: |
| c16 k16 | 132.7 ms / 2.24 / 270 | 2.10 | ≤ 124.6 ms (−8.1) | 1.93 | ≤ 114.1 ms (−18.6) |
| c16 k1 | 69.7 ms / 2.40 / 549 | 2.25 | ≤ 65.4 ms (−4.3) | 2.06 | ≤ 59.9 ms (−9.8) |
| c8 k8 | 88.9 ms / 2.33 / 210 | 2.19 | ≤ 83.5 ms (−5.4) | 2.00 | ≤ 76.5 ms (−12.4) |
| c1 | ≈ 2.27 tok/step, 87 tok/s | 2.13 | ≤ 24.5 ms (−6.1 %) | 1.95 | ≤ 22.4 ms (−14.0 %) |

- **Break-even**: the speculative path costs 62.2 ms at c16 k16 (132.7 − 70.5). Draft
  iterations go from about 4.6 per step to ≤ 3 (≈ 2.8) and ≤ 2 (≈ 1.8). With their share f of
  the 62 ms, depth 3 saves ≈ 62.2 × f × 0.39 and needs **f ≥ 0.33**; depth 2 saves
  ≈ 62.2 × f × 0.61 and needs **f ≥ 0.49** (verification rows save under 1 ms more). Only
  measurement settles f.
- **Verdict**: c16/c8 tok/s moved the same way in both boots against the control's range
  (c16 plateau run-to-run spread 128–133 ms), c1 not lower (hard condition), greedy diff 0,
  accepted by position as in the table. The two arms and the control solve
  `step(d) = fixed + D × iters(d) + R × rows(d)`, which also answers 11-30's open split
  between draft rows and the fixed part.
- **Time**: 2 arms × (2.5 + 1.5 min boots + 2 × 14 min runs) ≈ 68 min, bundle publish 5,
  side-container tests 3, restore 3, margin 10.

## Risks

- **First boot**: 1–2.5 min more per depth (index rebuild + new kernels); MemAvailable low
  18.88 GiB recorded on the head node, guards at 5/3 GiB, not expected to trip. Record the
  minimum anyway.
- **Warm-up at a depth other than 5 has never completed here** (depth 1 died at its first
  draft). Every other declaration keys on the config, so no further `KernelNotPreparedError`
  is expected; [INFERENCE], the first boot verifies it.
- **CopyDrafter**: `copy_drafts.max_drafts >= num_speculative_tokens` (default 16) only
  loosens; on traffic with copy hits the saved DSpark rows may be refilled by copy rows.
- **`num_verification_tokens` = max(depth, 16) stays 16**: the verification block does not
  shrink. Adaptive verification already trims c16 k16 to 2.28 verified rows, so depth 3
  saves draft iterations, not verification rows.
- **Online calibration warm prior**: priors are per position 0..4 and depth 2/3 use the first
  two/three, still applicable; the prior curvature `_WARM_PRIOR_CURVATURE * 4.0 / depth` is
  53 (depth 3) and 80 (depth 2) against 32, so the IRLS leaves the prior more slowly. Not a
  correctness issue.
- **Determinism**: one block per row, fixed sum order, `steps` only changes `m % steps` and
  the strides; greedy + block verification, so the depth changes speed, not output. Run the
  greedy diff probe as usual.
- **Stack under the arms**: `d2.json`/`d3.json` overlay the 1129 image, so they screen against
  the dev arm, not against 0873's scheduler. 0874 touches a file 0873 does not, so the patch
  applies after either 0873. The identifiers above are on 0873 as merged (`5ef4e7967`, head
  `35b1ad3d02b2`), relocked after that rework; the first lock, on the pre-tier 0873 head
  `96d5b3b93f14`, gave patch head `809f0c6468c1`, tree `7d0905184e73`, patchset sha256
  `67666a36b756…`, with the same 6 declaration tests and 28 scheduler tests (34 passed).

## Not done

No image built, nothing served, no node contacted. Nothing measured.
