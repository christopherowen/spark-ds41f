# RealMark RIPAL on tp4-ring 1209: copy drafts on and off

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

What RIPAL loads and our suites do not is copy drafts. `copy_drafts_max_drafts: 31` is new
on tp4-ring in 1209 (1126 had no copy drafts there), and RIPAL's tasks copy and transform
records out of a long history, the text copy drafts propose from. A copy step verifies up
to 32 rows a request. At temperature 1 a long copied draft is rejected early, so those
rows are mostly wasted, more so with more streams. The sink sampler also leaves its output
ring on exactly those steps (`sampled_width + 1 <= 32` fails at 31 drafts,
`packages/spark_ds41/spark_ds41/sampling/gpu_sink.py`), a suspect for the corruption.

## Variable

One: `copy_drafts_max_drafts` 31 (as released) against absent (copy drafts off, as 1126
ran). Everything else is the released tp4-ring profile, `adaptive_verification_c1_concave`
included.

- `tp4-1209.json`: `config/cluster.json` at `tp4-ring`, unchanged.
- `tp4-1209-no-copy.json`: the same with `speculative.copy_drafts_max_drafts` removed. Its
  resolved `--speculative-config` differs from the released one only by the missing
  `"copy_drafts_max_drafts":31`. It names a verbatim copy of the release's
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

Arms in order: released, no-copy, released again, no-copy again (a boot and a repeat
boot each).

## Runs

Pending.

## Conclusion

Pending.
