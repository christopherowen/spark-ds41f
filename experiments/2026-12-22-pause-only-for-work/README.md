# Pause a long prompt only for work that can use the pause

**Status: not built, not measured on a GPU.** Scheduler code only, no kernel or vLLM patch. Base commit: candidate-88 performance r4 (`e3dc0367d35`), so its image is the control.

**One variable:** when a long prompt's chunk is cut at layer boundaries.

## Why

A long prompt's 18,432-token chunk stops every three layers so that other requests can run a step. Any waiting request caused this, including another long prompt, which cannot run in a pause. The cuts were also fixed when the chunk started, so they stayed after the last chat ended.

Recorded in the four-prompt admission test of `bin/spark bench` (four cold 64K prompts at once, tp4-ring):

| Release | One prompt alone | First of four | Each later one |
|---|---:|---:|---:|
| 1209, no pauses | 6.00 s | 6.45 s | 6.43 s |
| 1221, pauses | 3.98 s | 5.58 s | 5.23 s |

No chat runs before the first of the four finishes, so nothing uses its 28 pauses. It loses 1.15 s more than on 1209, about 40 ms a pause. Other things changed between these releases, so this is an estimate of the cost, not a measurement of it.

## Change

- `_spark_has_concurrent_work_for_segments` counts only work that can use a pause: a decode with steps left, or a prompt with fewer than `min_tokens` (4,096) left to prefill and a free seat. Otherwise the chunk runs whole, as it does for a prompt that is alone.
- `_spark_next_prefill_segment` asks again at every pause. When nothing is left that could use the next ones, the rest of the chunk runs in one piece.

While a chat is streaming, nothing changes: it gets the same pauses.

## Expected

- Four 64K prompts at once: every first token about 1.1 s earlier, because the first prompt runs whole. The later ones run beside the first one's answer and keep their pauses.
- Ten 54K prompts at once: 4 to 6 s less if the answers are a few tokens, about 1 s if each takes 50 steps or more. This is from a small timing model that ran up to 20% slow on the four-prompt test.
- Stall suites: no change.

## Costs

A chat that arrives while only long prompts are waiting has no pause to join. The engine also decides the next chunk as soon as a whole chunk starts, because late admission signals at layer 30 and a chunk that is not a prompt's last stops at layer 20. So the chat can wait for the rest of this chunk and all of the next one, up to about 2.3 s at 16,000 tok/s. Today it waits for one piece. This is read from the code, not measured. A prompt that is alone already behaves this way.

Making whole chunks signal at their last layer would halve that wait. It is left out: in `2026-10-22-late-admission-prefill`, deciding the next chunk late made cold prompts 0.6 to 1.4% slower.

## Checks

- `tests/v1/core/test_prefill_pause_only_for_work.py`: 15 tests of the real decision code with stand-ins for vLLM. Under the old rule, the 4 that describe the new behaviour fail.
- `test_the_rest_of_a_chunk_in_one_piece_is_bit_identical`: the synthetic model gives the same output, hidden states and shared KV as an uncut run, from each boundary of the recipe, for both kinds of chunk.
- `test_prefill_layer_segments.py` has one new test, and two whose pauses came from a waiting long prompt now ask for them directly. These need vLLM and have not run.

## To measure

`screen.json` runs the release suite on the control and on two boots of this change. Its stall steps show whether chats keep their speed, and their probes show what a new chat waits beside running ones.

On each boot, also run the four-prompt test three times:

```sh
bin/spark --cluster-config experiments/2026-12-22-pause-only-for-work/tp4-dev.json bench --suites admission,prefill --compare none
```

Pass: first tokens earlier on both boots, and the stall steps within noise of the control. No suite sends a short question behind a queue of long prompts, so the cost above needs its own test before promotion.
