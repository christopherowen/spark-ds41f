# RealMark RIPAL on tp4-ring 1209: copy-draft cap 31 against 16

## Question

A site report on a four-node tp4-ring
(<https://gist.github.com/unsaltedbutter-ai/518e4d7532e7fd962ec9662df139673c>) measured, on
spark-ds41f-1209 against 1126, RealMark RIPAL decode about 30% lower at one stream and
about 50% lower at four, at 77-105K tokens of context, plus random truncated, mangled
submissions ("major word corruption"). Its short-context RigMark numbers were level.

Our recorded 1209 tp4-ring references already rule out two explanations:

- the engine grid's decode step at 64K, 256K and 1016K context is flat with depth and
  1-3% faster than its reference (`manifests/suites/2026-12-09-spark-ds41f-1209-tp4`);
- the `sampled` suite (temperature 1, top-p 1: the recipe default RIPAL runs at, since it
  sends no temperature) matches 1126 at c1, c8 and c16, draft acceptance included
  (`manifests/suites/2026-12-09-spark-ds41f-1209-tp4-sampled`).

What RIPAL loads and our suites do not is copy drafts. tp4-ring raised
`copy_drafts_max_drafts` from the engine default 16 (what 1126 ran: its sampled reference
drafts out to position 15) to 31 in 1209, and RIPAL's tasks copy and transform records out
of a long history, the text copy drafts propose from. A copy step verifies up to 32 rows a
request. At temperature 1 a long copied draft is rejected early, so those
rows are mostly wasted, more so with more streams. The sink sampler also leaves its output
ring on exactly those steps (`sampled_width + 1 <= 32` fails at 31 drafts,
`packages/spark_ds41/spark_ds41/sampling/gpu_sink.py`), a suspect for the corruption.

## Variable

One: `copy_drafts_max_drafts` 31 (as released) against absent, which is the engine default
16, the cap 1126 ran. Everything else is the released tp4-ring profile,
`adaptive_verification_c1_concave` included.

Copy drafts cannot be turned off on this profile. `SpeculativeConfig` builds a
`CopyDraftsConfig` whenever the method is DSpark with adaptive verification and greedy
drafts, with `max_drafts` defaulting to 16 (`vllm/config/speculative.py` in the image).
The arm file is named `no-copy` and its first run is labelled `no-copy` because the spec
was written on the opposite assumption; the counters show the truth (drafts out to
position 15, none beyond).

- `tp4-1209.json`: `config/cluster.json` at `tp4-ring`, unchanged.
- `tp4-1209-no-copy.json` (cap 16): the same with `speculative.copy_drafts_max_drafts`
  removed. Its resolved `--speculative-config` differs from the released one only by the
  missing `"copy_drafts_max_drafts":31`. It names a verbatim copy of the release's
  `upstreams.lock.json`, so doctor compares it with no qualified profile instead of
  refusing the deliberate difference as drift (the first start of the run did, before any
  boot).

## Workload

RealMark `ripal.py` at kindlingai/realmark `bf2ea3a` (git blob
`4c90d925e38d44a2c1385db7b7e8da9fb67a3491`, sha256 `e864957b0007…`), copied to
`~/spark-lab/inputs/realmark-bf2ea3a/ripal.py` on dgx1; `ripal_arm.py` checks the blob
before each run. Settings are the report's: seed 42, task schedule 1:16 2:8 4:4, 2 warmup
tasks a lane, 40,000-word history, max_tokens 2048, no-think system prompt, tool choice
auto, 60 s response deadline, streaming, extra body
`{"chat_template_kwargs":{"enable_thinking":false}}`, no temperature sent (recipe default
1.0, top-p 1.0), served name `deepseek-v4.1-flash`.

This reproduces an external report with its own harness. It is not a Sonar measurement,
and a fix still needs its verdict from the Sonar suites.

`ripal_arm.py` saves the engine's `/metrics` before and after each run and reports the
deltas of the speculative-decoding counters beside RIPAL's per-level score, aggregate
decode tok/s, task accuracy and corruption findings.

## Commands

Base commit: `9bf6d9a3aec` (origin/main), image `spark-ds41f:1209`.

```sh
ssh dgx1 'cd ~/projects/spark-ds41f && setsid -f scripts/lab.py run \
  experiments/2026-12-10-ripal-copy-drafts/ripal-copy-drafts-ab.json \
  > results/private/lab/ripal-copy-drafts-ab.log 2>&1 < /dev/null'
```

Arms in order: released (cap 31), cap 16 (labelled `no-copy`), cap 31 again, cap 16 again
(a boot and a repeat boot each).

Corruption flags are rare (the report counted 6, 0 and 1 in three runs), so
`ripal-copy-drafts-repeats.json` boots each arm once more and runs RIPAL three times at the
default temperature and once at temperature 0 on that boot. Greedy decoding at temperature
0 should never truncate or mangle a submission; a flag there would be an engine fault
rather than sampling.

```sh
ssh dgx1 'cd ~/projects/spark-ds41f && setsid -f scripts/lab.py run \
  experiments/2026-12-10-ripal-copy-drafts/ripal-copy-drafts-repeats.json \
  > results/private/lab/ripal-copy-drafts-repeats.log 2>&1 < /dev/null'
```

## Runs

All on `spark-ds41f:1209` (image `sha256:49905d5c…`, the release's) at tp4-ring, dgx1-dgx4,
2026-12-10, every boot warm (no kernels compiled). Decode is RIPAL's aggregate decode tok/s
(C=1 / C=2 / C=4); flags are RIPAL's "major word corruption" findings.

| run | cap | temp | decode C1 / C2 / C4 | score | flags (level) |
| --- | --- | --- | --- | --- | --- |
| ab `1209` | 31 | 1 | 94.8 / 142.1 / 204.8 | 2,335.7 | 2 (C4) + a loop at C4 |
| ab `no-copy` | 16 | 1 | 95.5 / 142.1 / 213.3 | 2,328.0 | 0 (C2 match 85.8%) |
| ab `1209-again` | 31 | 1 | 93.5 / 141.0 / 204.2 | 2,305.4 | 4 (C4) |
| ab `no-copy-again` | 16 | 1 | 96.0 / 150.1 / 202.2 | 2,342.6 | 2 (C4) |
| repeats `cap31-r-1` | 31 | 1 | 94.1 / 143.4 / 207.5 | 2,368.6 | 0 |
| repeats `cap31-r-2` | 31 | 1 | 95.1 / 144.5 / 210.0 | 2,347.3 | 3 (C4) |
| repeats `cap31-r-3` | 31 | 1 | 95.3 / 145.6 / 212.7 | 2,362.1 | 1 (C4) |
| repeats `cap31-r` | 31 | **0** | 94.8 / 140.6 / 211.8 | 2,370.7 | **1 (C1, L1/T16, 25%)** |
| repeats `cap16-r-1` | 16 | 1 | 96.1 / 142.0 / 217.1 | 2,368.1 | 3 (C2 x2, C4) |
| repeats `cap16-r-2` | 16 | 1 | C1 only | - | 1 (C1), then the engine crashed |
| repeats `cap16-r-3`, `cap16-r` t0 | 16 | 1, 0 | not run: no server | - | - |

Copy drafts went past five drafts on 2.3% of draft steps (509 of 21,804 in the first run).
Every run had exactly 7 length-capped requests (RIPAL's short probes). The site report's 1126
receipt reads 92.5 / 145.1 / 205.2 and 2,341.4; its 1209 runs read 64.5-65.7 / 80.4-82.4 /
95.5-100.7.

**A flagged submission** (`1209-again`, C=4, L4/T2, alternating case): the stream emits one
token a step near the end (`gO`, `oS`, ` E`), then a literal `?`, then closes the string
and the call normally (`finish_reason: tool_calls`). Another (L4/T4) put the start of the
tool-call closing markup into an argument: `"path": "/workspace/session-3/file-5.jsonl</｜DSML｜"`.

**The crash** (`cap16-r-2`, 19:14:02 UTC): the scheduler's sink check logged `numerical
corruption (NaN/Inf or runaway residual 2.14748e+09 at row 0); terminating request to contain
blast radius`. 2.14748e+09 is the report's ceiling, not a measured residual: the kernel
saturates a non-finite value, or any value of 2^31 or more, at 2,147,483,647
(`tilelang_sampling.py`). The terminate path stored a plain string in
`grammar_compile_error_reqs` (`packages/spark_ds41/spark_ds41/scheduler/mixin.py`), whose
values vLLM types `RequestError` (`EngineCoreOutput.error`, field 18); the API server's
decoder refused it (`msgspec.ValidationError: Expected object | null, got str - at
$[1][0][18]`), its output handler died and the server shut down. One request's containment
took the whole engine down. The window then restored production; the last two runs of the
arm found no server.

**The sink detector** logged 36 flagged rows (all draft zero, rejected and redrawn) on every
rank on the `cap16-r` boot by 19:13:31 UTC. The replies' `usage.sink_rejection` counts
committed output only, so the flagged replies show zeros: across the first run's 806 replies
one reply carries a flag.

## Conclusion

1. **No long-context decode regression in 1209 here.** Both caps read the report's 1126
   numbers at every level, ten runs over six boots. The report's 1209 slowdown belongs to its
   site or its own build of the image, not to the release. A fresh compile of every kernel reads the
   same (`experiments/2026-12-10-ripal-cold-jit`).
2. **The copy-draft cap does not cause the corruption.** Cap 31: 10 flags in 5 runs at
   temperature 1; cap 16 (1126's): 6 flags in about 3.3 runs. Both caps corrupt at similar
   rates.
3. **The flags are not shown to be a numerical fault.** An earlier version of this record
   said they were; the evidence does not carry it.
   - The temperature-0 flag (`cap31-r`, C=1, L1/T16, reverse words) is a full 256-word
     submission that starts reversed and drifts into removing vowels, the rule of the lane's
     remove-vowels tasks (`… gtr jckt prsm dmnd cn prsly …`). It is the model mixing two
     tasks' rules, not a broken token.
   - The sink detector's 36 flagged rows were all draft zero of steps whose output was
     discarded. One reply in the ten runs carries a `sink_rejection` count, and RIPAL did not
     flag it.
   - The flags RIPAL raises at the recipe temperature are early closes: a word broken mid-token
     or a stray `?`, `...` or `¿`, then the string and the call close normally. Counting
     submissions with fewer than 90% of the expected words over the nine temperature-1 runs:
     1 of 144 tasks at C=1, 4 of 128 at C=2, 14 of 128 at C=4.
   - The levels run different tasks: RIPAL draws each level's fixtures from its own seed, so
     no C=1 task appears at C=4. The same C=4 tasks close early run after run (L4/T2
     alternating case, L4/T3 pig latin, L4/T4 reverse words), so the C=4 concentration
     shows which tasks are hard. It does not show that concurrency causes the early closes.
   - The crash's runaway residual (below) is a real numerical event, once in this record, with
     its cause open.

   Whether the early closes are the model's own temperature-1 sampling or the verification
   path is `experiments/2026-12-10-ripal-c4-verification`.
4. **Not the `mhc_post` PDL race candidate-82 fixed** (`2065858af94`). An earlier version of
   this record named it the lead suspect; that was wrong. `mhc_post` read `comb`, `post` and
   `residual` before its PDL wait, and the kernel before it on GLP layers, `glp_steer`, writes
   them, but only for steered rows: `glp_steer` returns at once for an unmarked row
   (`tilelang/glp.py`), and the recipe steers only requests to
   `deepseek-v4.1-flash-weightless` (`config/cluster.json`, `glp`). RIPAL calls the stock name,
   so the race never touches its rows. The cause of the corruption is open.
   Later answered: the early closes happen without speculation
   (`experiments/2026-12-10-ripal-c4-verification`); the mangled `read_file` paths, a separate
   fault, were TP ranks verifying different copy drafts, fixed in candidate-82 r12
   (`experiments/2026-12-11-copy-path-band`).
5. **Separate bug: sink containment crashes the server.** The terminate path must store
   `RequestError(code=..., message=...)`, as vLLM's own grammar-error path does; the test
   `tests/v1/worker/test_blast_radius.py` checked the string form, so it did not catch this.
   Fixed on `candidate-82` in `3463700407d` (below).

## Candidate-82-r9 attempt (2026-12-10)

The plan was the repeats routine (two boots, each three runs at the recipe's temperature and
one at 0) on `spark-ds41f:candidate-82-r9` (`sha256:7e9f616a0b7f…`, on all four nodes), the
build that carries `2065858af94`. The lab runs only from `origin/main`, whose host code cannot
start a vLLM 0.35 image, so it ran by hand inside a lab window (`dgx1-1796934076`, opened
20:21:16 UTC): nodes synced to `faa13e597e4` (the commit naming r9),
`cluster start --replace --apply` with
`experiments/2026-10-26-spark-ds41f-candidate/candidate-82/tp4.json`, and a driver on dgx1
running `ripal_arm.py` and refreshing the window's heartbeat.

- Boot: ready in 82 s, no kernels compiled.
- **r9 crashed on RIPAL's first measured task**, 8 s into the run (20:23:55 UTC), on all four
  ranks: `AssertionError` at `assert num_masks == len(mapping)` in vLLM's
  `v1/worker/gpu/structured_outputs.py:111` (`apply_grammar_bitmask`), called from
  `spark_ds41/runner/mixin.py:2769` (`_spark_try_sample`). The step was one request's 7,961
  token prefill chunk with no draft tokens; RIPAL sends `tool_choice: auto`, and the grammar
  is the deployment's structural DSML closer (`dsv41-structural-dsml-v1`), which 1209 also runs
  without fault. A candidate-82 bug; RIPAL cannot measure r9.
- **Cause:** a rebase seam. The scheduler fills max(`num_speculative_tokens`,
  `num_verification_tokens`) + 1 bitmask rows per grammar request, 32 with copy drafts at 31.
  The V2 worker took its stride from `decode_query_len`, which vLLM 0.35 builds from
  `num_spec_tokens_for_verification` (= `num_speculative_tokens`, 5); 0.34 built it from
  `num_verification_tokens`, which our patch 0007 still redefines. So the worker expected 6
  rows, mapped one row for the prefill-finishing request and asserted.
- **Fix:** `2263565c352` on `candidate-82`, vLLM patch 0019: `VllmConfig.grammar_bitmask_stride`,
  read by both the scheduler and the worker. The 19-patch series replays from scratch (patch
  head `6ee00353b7c3`, tree `25f92d455bb6`). On dgx4, in a CPU-only r9 container with the three
  patched files mounted and the release tests' `deepseek_models` plugin:
  `test_copy_draft_bitmask_rows.py` passes 9 of 9 (without the patch its 5 new cases fail),
  and the worker's own `_build_grammar_mapping` maps 32 of 32 rows at the shared stride and 1
  of 32 at 6. The host suite: 993 of 996 pass; the 3 `test_topology` failures are the same
  without the change (the tests expect a three-node map; this site has the four-node ring).
- **Not changed:** r9's `decode_query_len` (6) also sizes the sampler's per-request rows, the
  batch sharder and the decode CUDA-graph query lengths, all 32 in 1209. Whether copy-draft
  steps past 5 drafts are handled elsewhere in candidate-82 is not checked here. (Later: they are not. vLLM patch 0020, `7d9233a6782`, sizes that width by the verified draft
  positions, 32 again.)
- Both fixes (`3463700407d`, `2263565c352`) and 0020 land in r11 (`7d9233a6782`). The r10 tag
  the profiles named was already taken: an r10 image was built on dgx4 at 08:56 UTC the same day
  from r9's vLLM tree, before either fix, so the corrected build is r11.

`ripal_arm.py` now prints its summary when the final `/metrics` scrape fails (an engine that
died during the run), with `counter_deltas` null and `engine_alive_after` false.

**The containment fix** (`3463700407d` on `candidate-82`) stores
`RequestError(code="numerical_corruption", ...)` and adds a test that sends the error through
vLLM's engine-output encoder and decoder. On dgx4, in a CPU-only container of the r9 image:
without the fix both scheduler tests fail, the new one with the server's `ValidationError`;
with the fixed `mixin.py` mounted, the file passes (4 passed, 3 CUDA-only skipped).
