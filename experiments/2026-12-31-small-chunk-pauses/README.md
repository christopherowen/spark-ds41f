# Fewer pauses in a small prompt chunk beside eight streams or more

**Status: measured on four Sparks (`tp4-ring`), two boots each. The times under *Calculated* were written before any run.** Base commit: `180101ae` (candidate-92 revision 7). Scheduler code only, no kernel or vLLM patch.

**One variable:** which layer pauses a chunk of 4,096 to 9,216 tokens keeps while eight or more requests decode.

## Why

A chunk of 4,096 tokens or more pauses at 2, 5, 8, 11, 14, 17 and 20 whatever its size, and the decodes get a step in each pause (`2026-12-23-deep-prompt-pacing` notes the same). With the step before the chunk, a prompt of 8K tokens waits for eight decode steps, as many as a whole chunk of 18,432. Beside 16 streams that is about 1.07 s of steps for 0.72 s of its own work.

## Change

`_spark_small_chunk_pause_stride` in `scheduler/mixin.py`: a chunk of at most half the usual tokens keeps every second pause (5, 11, 17), the set the backlog rule already uses. The larger of the two strides counts; they do not add up.

Every pause stays:

- beside fewer than eight decodes (`_SMALL_CHUNK_DECODES`). A step is short there, so the prompt would gain little and the streams' longest gap would nearly double;
- where experts are read from the drive (one and two Sparks): a layer's time does not go by its tokens;
- in chunks of more than half the usual tokens.

The rule goes by the chunk, so it also covers a short last chunk of a longer prompt and a follow-up with 4,096 to 9,216 uncached tokens.

## Calculated

Inputs, `tp4-ring`: a prompt of n tokens alone takes 0.247 s + 57.8 us x n (line through first words at 8K and 32K, candidate-90). A decode step takes 23, 134 and 281 ms with 1, 16 and 64 streams (candidate-90 rates) and 90 ms with 8 (`c8` of 1221), at 2.23 tokens a step for every number of streams, which is an assumption. 4 and 32 streams are interpolated. The pieces and steps come from the real scheduler methods.

Check: 131K beside 15 streams gives 8,448 tok/s; `2026-12-22-tp4-32k-chunk` measured 8,709.

One cold prompt of 8,192 tokens:

| Streams | First word | Longest gap of a stream | Steps a stream gets with such prompts back to back |
|---:|---|---|---:|
| 1 (rule off) | 0.90 -> 0.81 s (-10%) | 0.125 -> 0.228 s (+82%) | -44% |
| 4 (rule off) | 1.13 -> 0.93 s (-18%) | 0.154 -> 0.257 s (+67%) | -39% |
| 8 | 1.44 -> 1.08 s (-25%) | 0.193 -> 0.296 s (+53%) | -33% |
| 16 | 1.79 -> 1.26 s (-30%) | 0.237 -> 0.339 s (+44%) | -29% |
| 32 | 2.18 -> 1.45 s (-33%) | 0.286 -> 0.389 s (+36%) | -25% |
| 64 | 2.97 -> 1.84 s (-38%) | 0.384 -> 0.487 s (+27%) | -20% |

At 16 streams 4,096 tokens give 1.55 -> 1.02 s and 9,216 give 1.85 -> 1.31 s.

## What the streams lose

- **Smoothness beside one such prompt.** The gap grows as in the table. That column puts all of the fixed 0.247 s into layers 0 to 20. If it lay after them instead, the gap at 16 streams would go from 0.403 to 0.471 s. The truth is between the two and not known.
- **No tokens beside one such prompt.** When the old schedule would have given the first word, a stream has had about as many steps either way: the prompt's own work does not change.
- **Speed while such prompts keep coming.** The last column: the prompts finish sooner and take a larger share of the GPU. It assumes that the next prompt starts as soon as one ends, and is the main reason to refuse this change. With more than two step budgets waiting, the backlog rule already makes the same trade.
- **Short prompts** that arrive during a piece wait for up to six layers instead of three.

By tokens, six layers of a chunk of at most 9,216 are no more work than three of 18,432. By time they are, because each layer has a fixed part: 0.356 s at 9,216 tokens and 16 streams, against 0.321 s beside a whole chunk.

## Close to this

- `2026-12-24-candidate-90` and `2026-12-25-balanced-prefill-pauses`: fewer pauses by the prompts *waiting*. Keeping three pauses instead of one under a heavy backlog shortened p95 gaps by 26 to 35% and cost 6.5 to 7.8% throughput. The same trade is expected here in the other direction.
- `2026-12-25-pause-and-draft-arms`: other layers for every chunk. Ten pauses made a 131K prompt 24% slower for a 13% lower p99.
- `2026-12-22-pause-only-for-work`: no pauses when nothing could use them.

None goes by the size of the chunk.

## Runs

`python3` 3.10 on x86, vLLM and pytest replaced by stand-ins, the repository's `mixin.py`:

| Test file | With the change | With the rule off |
|---|---|---|
| `test_small_chunk_pauses.py` (new) | 15 passed | 10 passed, 5 failed as intended |
| `test_prefill_pause_only_for_work.py` | 16 passed | |
| `test_mid_size_prompts_pass.py` | 10 passed | |
| `test_waiting_prefix_hits.py` | 8 passed | |

An earlier form without the limit of eight decodes was dropped before any GPU run, for the rows with 1 and 4 streams above.

In revision 7's image with vLLM: the new file and the eleven existing test files of pauses, pacing and segments, 188 passed, 1 skipped; without the change the new file fails 5 of 15. The repository's own suite (`tests/`, 1,400 tests) first showed three new errors: the stand-in scheduler of `test_deep_prompt_pacing.py` had no `vllm_config`, which the new rule reads. With that line in the stand-in the result is the same as without the change.

## Measured

Revision 7's image with `mixin.py` mounted over it. Order of the boots: base, change, change, base. `stall.py`: 3, 15 or 31 streams write, then one new prompt comes, five times each; middle values. Files: `results/`.

First word of the new prompt, s:

| Prompt, streams | base, boot 1 / 2 | change, boot 1 / 2 | |
|---|---|---|---:|
| 6K, 15 | 1.398 / 1.404 | 0.907 / 0.968 | -33% |
| 8K, 15 | 1.525 / 1.535 | 1.039 / 1.061 | -31% |
| 6K, 31 | 1.586 / 1.617 | 1.067 / 1.085 | -33% |
| 8K, 31 | 1.695 / 1.726 | 1.174 / 1.212 | -30% |
| 6K, 3 | 0.934 / 0.913 | 0.913 / 0.911 | rule off |
| 8K, 3 | 1.061 / 1.056 | 1.049 / 1.048 | rule off |
| 16K, 3 | 1.519 / 1.510 | 1.540 / 1.513 | rule off |
| 16K, 15 | 2.007 / 1.987 | 2.000 / 1.950 | rule off |
| 16K, 31 | 2.199 / 2.178 | 2.174 / 2.148 | rule off |

Longest gap of any stream, s:

| Prompt, streams | base, boot 1 / 2 | change, boot 1 / 2 |
|---|---|---|
| 6K, 15 | 0.185 / 0.188 | 0.247 / 0.242 |
| 8K, 15 | 0.199 / 0.196 | 0.263 / 0.265 |
| 6K, 31 | 0.215 / 0.214 | 0.267 / 0.272 |
| 8K, 31 | 0.223 / 0.218 | 0.287 / 0.294 |
| 16K, 15 | 0.266 / 0.266 | 0.264 / 0.263 |
| 16K, 31 | 0.288 / 0.289 | 0.289 / 0.287 |

While 8K prompts come one after another for 60 s (`flow.py`, one boot each):

| | 15 streams, base | change | 31 streams, base | change |
|---|---:|---:|---:|---:|
| Prompts finished | 34 | 46 | 28 | 39 |
| Their first word | 1.619 s | 1.153 s | 1.965 s | 1.348 s |
| Characters a second of all streams | 783 | 651 (-17%) | 1,265 | 1,090 (-14%) |
| Time between two pieces of a stream, 99 of 100 | 206 ms | 288 ms | 251 ms | 326 ms |

With a short question every second beside them: its first word 0.308 s against 0.349 s at 15 streams, 0.344 s against 0.341 s at 31; 99 of 100 gaps under 326 against 524 ms at 15 streams, 495 against 416 ms at 31.

Writing alone (chat, code, edits, 1 and 16 streams, 20 s each): level but for two values of the first boot with the change, code for one stream 131 instead of 138 tok/s and chat for 16 streams 274 instead of 281; the second boot gave 138 and 280. The rule cannot act there.

Temperature 0: `experiments/2026-10-12-r6g/token_determinism_text.py --tokens 192 --wide` with a long prompt of 6,358 tokens (the rule acts beside 8 and 15 streams) and of 14,816: no token and no logprob differs in any case, and all digests are the same with and without the change.

## The rule, written before any run

Keep it if

1. the first word at 6K and 8K beside 15 and 31 streams is sooner in both boots than in both boots of the base;
2. the longest gap beside 6K and 8K is at most 20% above the base's own beside 16K (calculated: 10 to 11% at 8K);
3. 3 streams, and 16K prompts, stay within the spread of the base's boots: the rule does not act there;
4. `release` and `c32` show no `worse`, and `sonar_determinism.py --wide` shows no difference.

Result: 1 holds; 2 holds (at most 2% above the base's own gap beside 16K); 3 holds. 4 was only checked in part: the suites `release` and `c32` were not run.

## Not tested

The suites `release` and `c32`, and the new suite `mid-stall` itself: `stall.py` measures the same cases without the benchmark client. 64 KiB pages, the memory saver and other shapes. Output bits should not change, because the pauses are a subset of today's and the backlog rule already uses that subset. Other shapes with all experts in memory change too, each at half its own chunk; only `tp4-ring` numbers went into the calculation. No memory observations.
