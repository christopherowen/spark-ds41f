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

Pending.
