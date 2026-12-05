# Prefill yields to decode: vLLM 0873 on the spark-eb1a site's 1129 stack

> **On this repository's series.** The patch is `vllm/0873-sched-prefill-chunks-of-4-096-beside-decode-streams.patch`,
> byte for byte the one the spark-eb1a site screened and qualified (fork `aotsukiqx/spark-ds41f`,
> branch `site/on-main`, commits `43f40cdc9`, `5ef4e7967`, `11451e9c3`, `e819e841e`), applied
> after upstream main's candidate-77 series: `vllm/series` includes
> `experiments/2026-10-26-spark-ds41f-candidate/candidate-77/vllm/series` (0001..0871), so 745
> patches. `bin/spark --cluster-config experiments/2026-11-30-sched-yield/tp4-switched.json build
> prepare --lock --only vllm` prepared the tree: patch head `3831fe065515`, tree `364d5129e6fc`,
> recorded in `source.json`, `upstreams.lock.json` and the arm; its `scheduler.py` is byte
> identical to the site's overlay copy, `screen/scheduler.py` (sha256 `19602f6af11d…`). The
> site's own series carried one more patch under this one (its `0872`, a one-shot collective
> eligibility cap in `cuda_communicator.py`, on that fork only), so the heads the text below
> names (`18dafa86d889`, tree `e57e1f2f4937`, 746 patches, image `spark-ds41f:sched-yield-2`)
> are the site's build; the patch content is the same. The site's arms (`screen-1129*.json`, the
> dev arms of the qualification) extend that fork's site arm and resolve there;
> `tp4-switched.json` is this repository's arm of the patch (not built, not served here).
> Sections below are the record as it was written, except for this note.
>
> **Not in this pull request: the overlay copy and the two site records.** `screen/scheduler.py`
> and the records this one cites, `experiments/2026-11-30-sched-yield-screen` and
> `experiments/2026-12-01-sched-yield-qual` with their receipts, are on the fork's branch
> `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`. The pull request carries the record
> (`README.md`, `decision.md`, `results.json`, `base.json`, `candidate.json`, `source.json`, the
> lock), the patch with its `vllm/series`, and the arms as they ran (`tp4-switched.json`,
> `screen-1129.json`, `screen-1129-8192.json`). The two screen arms are the site's, as they
> ran: they extend the site's 1129 release and bind-mount
> `{checkout}/experiments/2026-11-30-sched-yield/screen/scheduler.py`, so they resolve only on
> the fork's `site/on-main` @ `0a6839903`, which carries both.

## For the window: the five facts the screening needs

- **The patch's commit**: vLLM `3da7dce024257ac6eb8318f2c53e25e29b1c32c4`
  (`git format-patch` of it is
  [vllm/0873-sched-prefill-chunks-of-4-096-beside-decode-streams.patch](vllm/0873-sched-prefill-chunks-of-4-096-beside-decode-streams.patch),
  sha256 `21c272897a3bc7cdb47bc1e283109e0eac3e0b549b8fb6d4b10fbfde490290c7`),
  applied after 0872 by the series as patch head
  `18dafa86d8898e07b1914d1aa62722190d0f4f53`. The patch was amended on
  2026-12-01 for the in-image release gate, which failed
  `tests/v1/core/test_sink_draft_zero.py::test_sink_log_names_the_flagged_rows_position`
  at both parameters: that test collects the scheduler's info lines from the
  Scheduler's construction and expected only its own `Sink:` line, and the
  patch's start-up line now comes first. The amendment is that test's
  assertion (it reads the `Sink:` line among the lines); `scheduler.py` is
  the file it was (sha256 of the first form `348206094a7a...`, patch head
  `35b1ad3d02b2`, tree `b9cad3fe7a7d`, image `spark-ds41f:sched-yield-1`:
  `experiments/2026-12-01-sched-yield-qual/`, fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`).
- **The overlay copy**: `screen/scheduler.py` (fork `aotsukiqx/upstream-pkg-tilelang` @
  `b9f0aa349`; not in this pull request), the whole patched `vllm/v1/core/sched/scheduler.py`,
  sha256
  `19602f6af11d4b6fe305d4ed10d5fd8aae2f97197527acb615672ca13f57d8a6`
  (the file's blob in that commit is `85ba732fbb16`).
- **The vLLM tree it is from**: `e57e1f2f493750a1765c3f2cb705e49ae766ddac`,
  production 1129's tree `e7ee039308cc` (0001..0872) plus 0873 as amended
  (the first form's tree was `b9cad3fe7a7d`; the two differ in
  `tests/v1/core/test_sink_draft_zero.py` alone, +2 and -1 lines);
  `bin/spark build prepare --lock` on this arm prepared that tree and its
  `scheduler.py` is the overlay copy.
- **The mount**: [screen-1129.json](screen-1129.json), the production image
  `spark-ds41f:1129` with
  `{checkout}/experiments/2026-11-30-sched-yield/screen/scheduler.py` (the overlay copy, fork
  `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`) bound read-only at
  `/opt/spark-ds41f/candidate/vllm/vllm/v1/core/sched/scheduler.py`.
  `bin/spark --cluster-config experiments/2026-11-30-sched-yield/screen-1129.json render <node>`
  differs from the image arm's command only in the image and that mount.
- **The tier**: `SPARK_DS41F_PREFILL_CHUNK_TIER`, read once when the
  Scheduler starts; unset, it is 4,096, the schedule screened on 2026-11-30
  step for step. A launch-parameter arm sets it at the top level,
  `"set": {"environment": {"SPARK_DS41F_PREFILL_CHUNK_TIER": "8192"}}`
  ([screen-1129-8192.json](screen-1129-8192.json)): its render differs from
  [screen-1129.json](screen-1129.json)'s by `--env
  SPARK_DS41F_PREFILL_CHUNK_TIER=8192` alone. The engine core logs one line
  a rank at start-up, `prefill chunks beside decode streams: 8192-token tier
  below 512K ...`, which is how the window checks that it took.

## Base and single variable

- **Base deployment commit**: `ed11efbf1` (`site/on-main`; production is
  `spark-ds41f:1129` on `tp4-switched-eb1a`): vLLM 0001..0872 on
  local-inference-lab/vllm `19f2c20e`, patch head `b9240334`, tree `e7ee0393`.
- **Candidate**: the same stack with vLLM `0873`
  ([the patch](vllm/0873-sched-prefill-chunks-of-4-096-beside-decode-streams.patch)):
  746 patches, patch head `18dafa86d889`, tree `e57e1f2f4937`, served from
  [tp4-switched.json](tp4-switched.json) as `spark-ds41f:sched-yield-2` (its
  first form, `sched-yield-1`, head `35b1ad3d02b2`, tree `b9cad3fe7a7d`,
  failed the release gate's two tests), or screened without an image from
  [screen-1129.json](screen-1129.json), at 4,096, or
  [screen-1129-8192.json](screen-1129-8192.json), at 8,192.
- **Intended variable**: the scheduler's prefill chunk threshold beside decode
  streams. Base, series up to 0872, lock, recipe, sizing, environment and serve
  options are production's.

## The change

`Scheduler._context_aware_chunk_threshold` (0751) steps the chunk threshold
down beside runnable decodes only from 256K computed tokens (4,096 at
256K..512K, 2,048 from 512K); below 256K a chunk stays at the site's full
`long_prefill_token_threshold`, 16,288. `0873` removes the 256K gate: with
`--prefill-yield short` and a runnable decode, a chunk is 4,096 at every
context below 512K. A solo prefill, or the option off, keeps full chunks.

The tier below 512K is a launch parameter since the screening of 2026-11-30
(`experiments/2026-11-30-sched-yield-screen` on `site/on-main`): at 4,096 the
worst decode wait beside a 131K prefill fell from 1.81-2.03 s to 0.70-0.82 s
and the long prefill itself from 6,907-7,506 to 4,361-5,220 tok/s (-30 to -41
%), so the owner chooses between 4,096 and 8,192 in the promotion window.
`SPARK_DS41F_PREFILL_CHUNK_TIER` replaces 4,096 with a positive multiple of
the 2,048 grid no larger than `long_prefill_token_threshold` (2,048, 4,096,
6,144, 8,192, 10,240, 12,288, 14,336 on the site's 16,288).
`Scheduler.__init__` resolves it once (`_resolve_decode_paced_chunk_tier`);
no step reads the environment. Unset or empty is 4,096, and any other value
is 4,096 too, with one warning that names it. The 2,048 tier from 512K and a
solo prefill's full chunks do not take it. With the variable unset, the chunk
and finish predicates of this scheduler and of the screened one agree on
43,904 threshold, context, decode-count and option combinations.

Removing the gate needs two more changes, both active only when decode peers
pace a chunk:

- **A short turn counts against the full chunk.** `_short_prefill_waiting` and
  the waiting pass tested a waiting prompt against its next *aligned chunk*,
  which 0751 had made the tier's. On the 4,096 grid a follow-up turn whose
  uncached delta misses the grid's remainder is not short, and waits behind
  the running prefill, in production up to the end of that prefill. Under the
  tier a prompt whose new tokens fit one *full* chunk (16,288) is short
  wherever it falls on the grid (`_prefill_fits_one_chunk`).
- **A short keeps the step until its prefill ends.** A short larger than one
  share needs more steps, and the running pass gives each step's share to the
  older prefill first (FCFS in `running`, one share per step), which held the
  admitted short to the end of the long prefill. `_short_inflight_prefills`
  keeps the long chunks yielding until the short's prefill ends; the long
  prefill's yield limit (`--prefill-yield-limit-s 10`) still bounds its wait,
  and a held first token or the decode interleave still pauses every chunk.

Without decode peers both tests are the aligned one they were, so nothing
changes: solo chunks, the admission of shorts and the interleave are 1129's.

## Why

Production 1129, read-only on 2026-11-30 (3,068 requests): a prefill runs in
about 65% of the busy time, uncached prompt tokens are 3.3x the output tokens,
and a turn's uncached delta is p50 700-1,700 and p90 3,500-7,200 tokens, so
the 256K gate never steps in. The release suite's stall rows read 1.83-1.98 s
of worst decode wait per 16,384-token chunk (stall-3/11/15 on the 1129
baseline), with prefill under 3/11/15 decode streams at 7,506 / 6,907 / 7,476
tok/s. At 4,096 a chunk step is about a quarter of a full one, and short turns
enter at 4,096-token boundaries instead of 16,288-token ones.

## Tests (2026-12-01, not built or served)

`python -m pytest tests/v1/core/test_aligned_prefill_chunks.py
tests/v1/core/test_prefill_yield.py` on the 0873 tree (patch head
`35b1ad3d02b2`), CPU only (macOS, Python 3.12, torch 2.7.0 with the dtype
names the tree names at import shimmed, no GPU and no Triton): **38 passed**.
The three tests that pin unchanged behavior (full chunks without decode
peers, with the option off, and a turn straddling the full grid without decode
peers) pass on 1129's scheduler too; the eight tests of the new contract fail
on it and pass on 0873. Ten pin the tier variable: the tier is 4,096 unset,
empty and set to 4,096; 8,192 paces a long prompt at 8,192, and 6,144 keeps
every boundary on the 2,048 grid (a cached prefix keeping the grid absolute);
0, 5,000, `abc` and a value over the threshold fall back to 4,096 with one
warning each; every grid multiple up to the threshold is taken; the start-up
line names the tier; and the 2,048 tier from 512K, a solo prompt and a
disabled option are unchanged under it. On the scheduler without the variable
those eight fail and the other thirty pass, the default and the untouched
paths included; the previous 28 tests pass unchanged on this one.
`tests/v1/core/test_scheduler.py` and nine neighbouring files were attempted
in the same environment on 2026-11-30 (499 passed, 291 failed on "Failed to
infer device type" and model inspection, the device-less environment, none in
the two files above); the in-image release tests remain their gate.

## Window: screen it without an image

The image puts `/opt/spark-ds41f/candidate/vllm` first on `PYTHONPATH`
(`docker/Dockerfile`), so one bind mount carries the patch:
[screen-1129.json](screen-1129.json) extends the frozen 1129 recipe on
`tp4-switched-eb1a` with

```json
"container": { "mounts": [
  ["{checkout}/cache", "/cache", "rw"],
  ["{checkout}/experiments/2026-11-30-sched-yield/screen/scheduler.py",
   "/opt/spark-ds41f/candidate/vllm/vllm/v1/core/sched/scheduler.py", "ro"]
] }
```

(`set` replaces the mount list whole; the model's own mounts are added back.)
`screen/scheduler.py` is the 0873 tree's file, byte for byte. It is not in this pull
request: it is on fork `aotsukiqx/upstream-pkg-tilelang` @ `b9f0aa349`, and the arm reads it
from `{checkout}`, so every node's checkout has to carry it, as the site's did by Git, for
`doctor` and `cluster start` to agree on the mount.

1. Publish: relay the branch to the four nodes by bundle and detach each at
   the commit (the site's `site/on-main` @ `0a6839903` on the fork, which carries the 1129
   release the arms extend and the overlay copy). Take the window (`scripts/lab.py window open`).
2. The reference: `release-eb1a` v4 (`config/suites/release-eb1a.json` on the fork's
   `site/on-main` @ `0a6839903`) is the suite the recorded 1129 reference ran, so run it
   unchanged and compare with `manifests/suites/2026-11-29-spark-ds41f-1129-tp4-switched`
   (the same branch). The long-context row lives in a new suite, `release-eb1a-context`
   (`config/suites/release-eb1a-context.json`, the same branch), so it needs a 1129 run of
   that suite beside the candidate's.
3. `bin/spark --cluster-config experiments/2026-11-30-sched-yield/screen-1129.json
   cluster start --apply`, then check the mount took:
   `docker exec spark-ds41f python3 -c "import inspect, vllm.v1.core.sched.scheduler
   as s; print(s.__file__, '_short_inflight_prefills' in inspect.getsource(s.Scheduler))"`,
   and the tier: `docker logs spark-ds41f 2>&1 | grep 'prefill chunks beside decode
   streams'` prints one line a rank, `4096-token tier` on this arm.
   `bin/spark --cluster-config <the same> doctor --live`.
4. `bin/spark --cluster-config <the same> bench --suite release-eb1a --compare
   manifests/suites/2026-11-29-spark-ds41f-1129-tp4-switched --cool-below 60`,
   then `--suite release-eb1a-context --compare <the 1129 run of it>`.
5. The 8,192 tier: steps 3 and 4 with
   `experiments/2026-11-30-sched-yield/screen-1129-8192.json` (the same mount,
   one more `--env`), the log line reading `8192-token tier`.
6. Stop, detach every node at the site's commit, restore `config/cluster.json`,
   `doctor --live`, close the window.

Read: `stall-3/11/15` (worst decode wait, prefill tok/s under decode streams,
decode steps a chunk holds), `prefill` 32K/131K/262K, `c8`, `c16`, `poisson`,
and in the context suite `c8-context-131k`.

**Expected.** The screening of 2026-11-30
(`experiments/2026-11-30-sched-yield-screen` on `site/on-main`, two boots of
this overlay against both of the record's) is the 4,096 tier's result: worst
decode wait in the stall rows 1.81-2.03 s -> 0.70-0.82 s, decode step p90
1.78-1.85 -> 0.60-0.65 s, solo prefill, `c8` and `c16` unchanged, the long
prefill beside 3 / 11 / 15 decode streams -30.5 / -36.9 / -40.8 % (17-19 s
becomes 25-30 s), and under a stream of short turns the long prompt's first
token 6-19 s later while the short turns beside it wait half as long (at most
2.06 -> 0.97 s). At 8,192 a chunk step is about twice the 4,096 one's, so the
worst decode wait and the long prefill's own speed should each land between
the record's and the 4,096 boots', and the stall steps should heat spark-141e
less (84.9 C at 4,096). Solo prefill, `c1` and the engine grid do not change
at either tier.

**Risks.** Heat: the stall steps run four times the chunk steps at 4,096, so
keep `--cool-below 60` and watch spark-141e. Long-prompt TTFT under a stream
of short turns: every short re-arms the long prefill's 10 s yield limit; read
`poisson`'s TTFT (the screening's probe found no chunk waiting near the limit
at the suite's rate). If the prefill loss dominates the decode gain at both
tiers, the next lever is the interleave cadence (count prefill tokens instead
of estimated seconds, or raise `_PREFILL_DECODE_STALL_THRESHOLD_S`), one
change at a time. If the solo `prefill` rows move, the mount is not the only
difference; if the start-up line is missing, the image's scheduler ran.

## Runs

Screened by bind mount on 2026-11-30 (two boots of `release-eb1a` v4's c16, c8,
stall-3, stall-11, stall-15 and prefill steps against the 11-29 record; the
receipts are `experiments/2026-11-30-sched-yield-screen` on `site/on-main`):
the numbers under **Expected** above, at 4,096. That run used the overlay of
patch head `96d5b3b93f14` (sha256 `5a185b1a647e`), whose schedule with the
variable unset is this one's.

The image arm follows the same gates as `experiments/2026-11-29-site-on-main` (on the fork's
`site/on-main` @ `0a6839903`) once the owner picks the tier: release tests in the image, the
determinism gate, `release-eb1a` on two boots.
