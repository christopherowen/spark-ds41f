# RealMark RIPAL on tp4-ring 1209 with freshly compiled kernels

## Question

The site report on a four-node tp4-ring
(<https://gist.github.com/unsaltedbutter-ai/518e4d7532e7fd962ec9662df139673c>) measured RIPAL decode
on spark-ds41f-1209 at 64.5-65.7 / 80.4-82.4 / 95.5-100.7 tok/s (C=1 / C=2 / C=4, 77-105K tokens of
context), against 92.5 / 145.1 / 205.2 on 1126, while its short-context RigMark decode was level.
The same release on our tp4-ring reads 93.5-96.1 / 140.6-150.1 / 202.2-217.1 over ten runs
(`experiments/2026-12-10-ripal-copy-drafts`), so the slowdown is not the release's configuration.

The report built its image from the release tag (`dd8841721`, the same commit) and compiled every
kernel on its first boot: its TileLang cache directory for 1209,
`0.1.16_snapshot_b3c34674…`, was new, and a cold-cache control (all JIT caches emptied, full
recompile) read the same. Every one of our runs booted on warm caches. Our TileLang directory of the
same name holds 2,400-3,900 kernels per node, compiled by the candidates and releases that shared
TileLang 0.1.16 since 2026-11-24. If a kernel a fresh 1209 compile produces is slower than the cached
one our nodes load for it, our runs would hide the report's slowdown.

## Variable

One: the four JIT caches the release names (`TILELANG_CACHE_DIR`, `CUDA_CACHE_PATH`,
`TRITON_CACHE_DIR`, `VLLM_CACHE_DIR`/`VLLM_CACHE_ROOT`) point at a new empty directory,
`/cache/spark-ds41f/jit-cold-20261210/`, so the first boot compiles every kernel from the image's
own sources, as `bin/spark cache clear` leaves a site. Everything else is the released tp4-ring
profile (`tp4-1209-cold-jit.json`); the released caches are not touched. The lock is a verbatim copy
of the release's, so doctor does not refuse the changed environment as drift.

## Workload

RIPAL exactly as `experiments/2026-12-10-ripal-copy-drafts` ran it (`ripal_arm.py` is a copy):
realmark `bf2ea3a`, seed 42, schedule 1:16 2:8 4:4, 40,000-word history, max_tokens 2048, thinking
off, tool choice auto, the recipe's temperature. Two runs on each of two boots: the first boot
compiles (cold), the second loads what the first compiled (the report's warm runs).

## Commands

```sh
ssh dgx1 'cd ~/projects/spark-ds41f && setsid -f scripts/lab.py run --keep-open \
  experiments/2026-12-10-ripal-cold-jit/ripal-cold-jit.json \
  > results/private/lab/ripal-cold-jit.log 2>&1 < /dev/null'
```

## Runs

`spark-ds41f:1209` (the release's image, `sha256:49905d5c…`) at tp4-ring, dgx1-dgx4, lab window
`dgx1-1796939447`, 2026-12-10, nodes at `33d4355ca56`. Decode is RIPAL's aggregate decode tok/s;
draft and accepted tokens are per draft step, from the engine's `/metrics` deltas over the run.

| boot | run | decode C1 / C2 / C4 | score | draft / accepted per step | flags |
| --- | --- | --- | --- | --- | --- |
| cold: ready +1,050.8 s, 3,663 kernel files compiled on every node | `cold-1` | 94.7 / 144.9 / 210.5 | 2,376.1 | 2.12 / 1.48 | 0 |
| | `cold-2` | 95.0 / 143.1 / 199.1 | 2,349.9 | 2.13 / 1.49 | 1 |
| repeat: ready +72.1 s, nothing compiled | `cold-again-1` | 94.1 / 145.7 / 205.9 | 2,339.5 | 2.15 / 1.50 | 3 |
| | `cold-again-2` | 95.2 / 141.3 / 209.3 | 2,368.0 | 2.13 / 1.50 | 2 |

The warm runs of `experiments/2026-12-10-ripal-copy-drafts` read 93.5-96.1 / 140.6-150.1 /
202.2-217.1, with 2.13-2.17 draft and 1.50-1.53 accepted tokens per step. The cold boot took as
long as the report's first boot (+1,067 s).

Truncated submissions (fewer than 90% of the expected words, `finish_reason: tool_calls`), the
class the report calls word corruption: 3 at C=1, 1 at C=2 and 3 at C=4 over the four runs. Each
ends as the report's do: a word broken mid-token or a stray `?`, then the string and the call
close normally.

## Conclusion

A fresh compile does not reproduce the report's slowdown. Every level of every run, on the
compiling boot and on the boot that loads its kernels, reads the release's warm numbers, and
the verifier drafts and accepts as many tokens a step as on warm boots. Compiling during the boot
does not skew adaptive verification either: the compiling boot drafts as the repeat boot does.

The report's 1209 decode (64.5-65.7 / 80.4-82.4 / 95.5-100.7) is therefore not the release's
kernels as a fresh site compiles them. Its aggregate barely grows with streams (65 to 100 tok/s
from C=1 to C=4, against 95 to 210 here), which points at something serial on that site. What
would separate it there: the engine's `vllm:spec_decode_num_*` counters across a RIPAL run (as
`ripal_arm.py` records them), GPU clocks and throttle reasons during the C=4 level, and per-thread
CPU of `VLLM::EngineCore`, `VLLM::Worker_TP` and `sparknet-proxy`, which `cpu_affinity.py` pins
to CPUs 17, 18 and 19.

The `jit-cold-20261210` caches (`/cache/spark-ds41f/jit-cold-20261210/` on every node) serve no
profile and can be removed.
