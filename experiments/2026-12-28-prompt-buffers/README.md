# Buffers for long prompts hold experts between them

**Status: measured, 2026-12-28; nothing here is promoted. Take `body-4k` into the next candidate; keep 32K chunks.**

Base commit: `037fb985604` (`exp/2026-12-27-candidate-91`, r5). Shape: `tp1`. The branch changes `packages/spark_ds41` only; the arms mount it over the r5 image.

One Spark reads most experts from the drive, so memory is worth most as expert slots. Buffers with a row for every token of the largest prompt chunk (32,816 rows) keep their full size at all times, while a decode step uses the first few rows. `experiments/2026-12-27-one-spark-limits` listed them.

## The change

`spark_ds41/prompt_memory.py` allocates such a buffer at a fixed address and leaves only its first 4,096 rows in memory between long prompts (1,024 at first, see the arms). Before a prompt step of that many rows, the last expert slots give up their memory (as in candidate 91, `prefill_memory_slots`) and the buffers get all their rows; four small steps after the prompt it goes the other way. Addresses never change, so captured graphs stay valid. It is on wherever `prefill_memory_slots` is above 0, which is `tp1` only; other shapes allocate as before.

| Buffer | At 32K chunks | Between long prompts, 1,024 rows kept |
| --- | ---: | ---: |
| Engram's staged rows, embeddings, draft hidden states, attention candidates, compressor, LoRA part, router top-k | 1.60 GiB | 0.05 GiB |
| vLLM's two scratch workspaces | 0.66 GiB | what small steps and graphs have asked for: 0.09 GiB with short prompts, 0.30 GiB with prompts near 1,000 tokens |
| placeholder output of a prompt chunk that is not the last | 0.31 GiB | 0.01 GiB |
| scratch of the L2-ticket kernel | 32 MiB **per layer**, kept for good from the layer's first use | one for all layers, 1 MiB |

Keeping 4,096 rows takes 0.18 GiB more. The last row is a leak in candidate 91: 12 of 40 layers had such a buffer after a few long prompts (`live-after-1`), and all 40 would hold 1.25 GiB. Layers whose experts share a slot pool run one after another and the kernel leaves its tickets at zero, so one buffer serves them all.

## Arms

| Arm | Difference | Slots, of which without memory in long prompts |
| --- | --- | --- |
| `base.json` | candidate 91 r5 | 5,346, 400 |
| `buffers.json` | the change with 1,024 rows kept, and the freed memory as slots | 5,513, 567 |
| `buffers-60k.json` | `buffers` with chunks of 61,440 tokens and the KV cache they need | 5,366, 1,216 |
| `body-4k.json` | 4,096 rows kept: a prompt step below that drops no experts; PyTorch's cached memory is released before each step of 1,024 to 4,095 rows | 5,472, 526 |
| `body-4k-60k.json` | the same rows with chunks of 61,440 tokens | 5,355, 1,205 |

```
experiments/2026-12-28-prompt-buffers/arm.sh NAME PROFILE c1,c4,short,prefill,long,again OUTDIR
experiments/2026-12-28-prompt-buffers/arm.sh NAME PROFILE mid OUTDIR
```

`SONAR` names a Sonar checkout. `client.py` runs at temperature 0. `runs/` holds the output of every boot, named by its node: sp5 (`spark-0013`) or sp7 (`spark-0015`), both on kernel 7.0.0-1027-nvidia with 4 KiB pages.

## Results

2026-12-28, 03:10 to 05:58 UTC, two boots an arm where two values stand. Decode is tok/s after the first token (harmonic mean of the group's requests), prompt times are to the first token. Every answer (1,040, temperature 0) is the same, by hash, in every boot of every arm.

| Group | candidate 91 r5 | `body-4k` | `buffers` | `buffers-60k` | `body-4k-60k` |
|---|---:|---:|---:|---:|---:|
| prose, 1 stream | 16.91, 16.89 | 17.02, 17.14 (+1.0%) | 17.05, 17.06 (+0.9%) | 16.86, 16.85 (-0.3%) | 16.82 (-0.5%) |
| code, 1 stream | 20.92, 20.84 | 21.26, 21.17 (+1.6%) | 21.29, 21.33 (+2.1%) | 20.96, 20.95 (+0.4%) | 20.95 (+0.3%) |
| prose, 4 streams | 25.79, 25.52 | 26.27, 26.09 (+2.0%) | 26.38, 26.62 (+3.3%) | 25.60, 25.45 (-0.5%) | 25.58 (-0.3%) |
| code, 4 streams | 28.24, 28.41 | 29.65, 29.22 (+3.9%) | 28.96, 29.79 (+3.7%) | 28.95, 28.41 (+1.3%) | 28.29 (-0.1%) |
| prose, 1 stream, after long prompts | 17.94, 17.86 | 18.09, 18.08 (+1.1%) | 18.17, 18.07 (+1.2%) | 17.85, 17.89 (-0.1%) | 17.90 (+0.0%) |
| code, 1 stream, after long prompts | 22.50, 22.41 | 23.03, 22.69 (+1.8%) | 22.90, 23.09 (+2.4%) | 22.53, 22.52 (+0.3%) | 22.57 (+0.5%) |
| a prompt of about 20 tokens | 0.86, 0.86 s | 0.84, 0.83 s (-2.5%) | 0.83, 0.85 s (-2.5%) | 0.86, 0.85 s (-0.4%) | 0.86 s (+0.0%) |
| prompts of 24K to 29K tokens | 15.81, 15.85 s | 15.94, 15.95 s (+0.7%) | 15.99, 15.98 s (+1.0%) | 16.75, 16.73 s (+5.7%) | 16.70 s (+5.5%) |
| prompts of 104K to 114K tokens | 42.87, 43.00 s | 43.05, 43.02 s (+0.2%) | 42.96, 43.09 s (+0.2%) | 38.14, 38.14 s (-11.2%) | 38.11 s (-11.2%) |
| a prompt of 382K tokens | 128.2, 128.5 s | 128.6, 128.6 s (+0.2%) | 128.4, 128.6 s (+0.1%) | 118.8, 119.0 s (-7.4%) | 118.6 s (-7.6%) |
| the 48 tokens after a prompt of 104K to 114K | 14.53, 14.75 | 14.46, 14.23 (-2.0%) | 14.46, 14.41 (-1.4%) | 11.26, 11.25 (-23.1%) | 11.14 (-23.9%) |
| lowest memory available | 3.3, 3.3 GiB | 3.8, 3.7 GiB | 3.2, 3.5 GiB | 2.9, 3.0 GiB | 2.9 GiB |

Prompts of ordinary agent size, on engines that had only answered four warm-up questions (group `mid`):

| Group | candidate 91 r5 | `body-4k` | `buffers` | `buffers-60k` |
|---|---:|---:|---:|---:|
| one prompt of 406 to 893 tokens | 8.19, 8.18 s | 8.09, 8.09 s (-1.2%) | 8.06 s (-1.5%) | 8.18 s (-0.1%) |
| the 64 tokens after it | 16.60, 16.66 | 16.83, 16.81 (+1.2%) | 16.73 (+0.6%) | 16.81 (+1.1%) |
| one prompt of 1,034 to 3,565 tokens | 9.93, 9.89 s | 9.37, 9.38 s (-5.4%) | 10.04 s (+1.3%) | 10.80 s (+9.0%) |
| the 64 tokens after it | 17.93, 17.90 | 19.02, 19.21 (+6.7%) | 17.37 (-3.0%) | 15.40 (-14.1%) |
| four prompts of 261 to 2,400 tokens at once | 14.29, 14.24 s | 14.38, 14.37 s (+0.8%) | 14.38 s (+0.8%) | 15.17 s (+6.4%) |
| their 64 tokens each | 35.23, 34.55 | 35.88, 35.74 (+2.6%) | 35.08 (+0.6%) | 32.33 (-7.3%) |
| lowest memory available | 4.3, 4.3 GiB | 3.6, 3.6 GiB | 3.5 GiB | 3.5 GiB |

- **`body-4k` is the version to take.** Decode gains 1 to 4%, prompts of 1,000 to 4,000 tokens start 5% sooner and the answer after them runs 7% faster, and no group loses more than the 2% in the 48 tokens after a long prompt. Slots for `tp1`: `global_slots` 5,472, `prefill_memory_slots` 526.
- **60K chunks: no.** They read each expert once for nearly twice the tokens, so prompts above 100K tokens are 7 to 11% faster. But a prompt step then leaves 4,150 experts in memory, not 4,946: prompts of 24K to 29K tokens take 6% longer, the tokens after a long prompt come 23% slower, and four prompts of agent size at once lose 7% in decode. The profiles stay here for a use that is mostly very long prompts.
- With 4,096 rows kept and no other care, available memory sank with every prompt of a new length, to 2.46 GiB (`body-4k-1`, 5,502 slots): PyTorch kept the blocks of each size. Releasing them before each such step, and 30 slots fewer, keep 3.15 GiB in the worst group.
- One group of `body-4k-1` took 20 s to its first token where all others took 14 to 15: its reads (303 GB, not 230) fit four requests that reached the engine in two steps. No other boot shows it.

### Earlier versions, and boots that failed or do not count

| Boot | Commit | Slots | What happened |
| --- | --- | --- | --- |
| `buffers-128-1` | `7589d23b410` | 5,474, 528 | after the first long prompt the slots did not get their memory back: 3.00 GiB must stay available and 2.99 would have. Its groups after that ran with 4,946 slots |
| `buffers-2`, `buffers-3` | `f5ffdc638aa` | 5,438, 492 | good, without the workspaces: the hook sat in a method that vLLM's runner overrides |
| `buffers-60k-1` | `f5ffdc638aa` | 5,260, 1,110 | the same refusal, 2.93 GiB; its two groups after the long prompts do not count |
| `buffers-60k-2` | `f5ffdc638aa` | 5,260, 1,110 | good |
| `live-after-1` | `ff7e126332a` | 5,438, 492 | lists what stays allocated after long prompts (`live-after.patch`) |
| `failed-start-1`, `-60k-1`, `-60k-2` | `d6c493cde64` | as `buffers`, `buffers-60k` | stopped by the startup guard (3 GiB) while graphs were captured: the workspaces were swapped just before and still had all their memory. They are now swapped when the slots first take theirs |
| `final-2` (`buffers`) | `d6c493cde64` | 5,513, 567 | the code of `final-1` (`e72001cfa40`) but for that; it started with little to spare |
| `body-4k-1`, `body-4k-60k-1` | `110b5f5d606` | 5,502, 556 and 5,355, 1,205 | 4,096 rows kept, cached memory not yet released; all other `body-4k` boots are `1972a1d57b8` |
| `base-r5-2`, last two requests | | | another start's checks ran beside them for some seconds, by mistake |

| Group | `buffers-128-1` | `buffers-2` | `buffers-3` | `buffers-60k-1` | `buffers-60k-2` |
|---|---:|---:|---:|---:|---:|
| prose, 1 stream | 17.09 | 17.06 | 17.07 | 16.77 | 16.78 |
| code, 1 stream | 21.20 | 21.07 | 21.09 | 20.68 | 20.70 |
| prose, 4 streams | 26.56 | 25.82 | 25.97 | 25.49 | 25.33 |
| code, 4 streams | 29.20 | 28.57 | 29.24 | 27.89 | 27.39 |
| prose, 1 stream, after long prompts | 17.28 | 17.98 | 18.04 | 15.77 | 17.79 |
| code, 1 stream, after long prompts | 21.38 | 22.70 | 22.71 | 18.93 | 22.31 |
| prompts of 24K to 29K tokens | 15.93 s | 15.94 s | 15.94 s | 16.66 s | 16.66 s |
| prompts of 104K to 114K tokens | 43.02 s | 42.89 s | 43.10 s | 38.07 s | 38.01 s |
| a prompt of 382K tokens | 128.9 s | 128.4 s | 128.8 s | 118.7 s | 118.7 s |

## Tests

- `tests/test_prompt_memory.py` (7): the rows come and go at one address, a captured graph keeps working, a workspace keeps what small steps and graphs asked for, the runner swaps before it captures, layers share the ticket scratch.
- `tests/kernels/moe` without the router's file passed on `d6c493cde64`, the sampler, prompt rows, adaptive verification and Lite on `ff7e126332a`; the slot-pool and memory tests passed again on `1972a1d57b8`.
- 34 tests fail on r5 itself without this change (`test_deepseek_v4_1_layer_segments.py` 29, `test_deepseek_v4_1_ced_model.py` 4, `test_deepseek_v4_1_glp.py` 1): their stand-ins lack a field added by `16c8cd66801`.
