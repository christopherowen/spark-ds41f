# Let a mid-size prompt pass a long one

**Status: not built, not measured on a GPU.** Base commit: the one before it on this branch (`exp/2026-12-22-lossless-levers`). Scheduler code only, no kernel or vLLM patch.

**One variable:** which prompts may prefill ahead of a long prompt that is already prefilling.

## Why

The recipe prefills one long prompt at a time, and only a prompt that fits in one 18,432-token chunk counts as short enough to pass it. Reading the scheduler and replaying its step order turned up two problems:

1. **A prompt of 20,000 to 250,000 tokens waits for the whole long prompt**, however long that is.
2. **While other requests are decoding, prompts of 4,096 to 18,432 tokens do not pass either.** Both prompts are held back so the decodes can run. The next step is then forced to be a prefill step, and the long prompt always takes it. Only prompts under 4,096 tokens are protected.

The second one also stops the running streams. Past 524,288 tokens a long prompt advances in 2,048-token chunks. Those are too small to be split by layer, so on a forced step they run whole, with no decode beside them. The waiting prompt keeps forcing the next step, so no stream gets a token until the long prompt ends.

## Change

A prompt is now also short if it has at most a quarter of the tokens left that the long one has. Three rules protect the long prompt:

- When other prompts have prefilled half its length ahead of it, no further prompt of several chunks may pass.
- It still gets a chunk at least every 10 s, as today.
- It gives a step away once in a row. If the shorter prompt could not start, for example with no free KV memory, the next prefill step is the long prompt's.

Nothing changes when no long prompt is running.

## Replay

`python3 replay.py <mixin.py>` calls the real scheduler methods, old and new, in the step order of the engine patches. It is not the engine: it assumes 15,200 prefill tok/s, 30 ms a decode step, and no other costs.

A 1M-token prompt starts first and the others arrive 5 s later. Times are seconds from arrival to first token.

| Decoding | Arrives | Its first token, today | With the change | Long prompt, today | With the change |
|---:|---|---:|---:|---:|---:|
| 0 | 10K | 1.7 | 1.7 | 66.5 | 66.5 |
| 0 | 40K | 64.6 | 3.7 | 67.0 | 68.5 |
| 0 | 200K | 75.1 | 15.7 | 67.0 | 79.2 |
| 8 | 10K | 80.4 | 1.8 | 84.5 | 106.4 |
| 8 | 40K | 103.7 | 4.1 | 105.5 | 108.7 |
| 8 | 200K | 116.5 | 18.4 | 105.5 | 121.5 |
| 8 | ten of 40K, 6 s apart | 91.0 (mean) | 3.8 (mean) | 105.5 | 137.2 |

In the fourth row the eight streams stop for 31.2 s today, and for at most 0.18 s with the change. That is also why the long prompt ends later: today it finishes sooner because nothing else runs.

## Costs

The long prompt gets its first token later, by about the time the prompts that passed it take. Total work is the same.

## Checks

`tests/v1/core/test_mid_size_prompts_pass.py`: 10 tests with stand-ins for vLLM's queue. The engine's own scheduler tests, `test_prefill_yield.py` and `test_prefill_layer_segments.py`, need the image and have not been run.

## To measure

- `screen.json` checks that ordinary traffic does not change. Its control is the previous commit's arm.
- No suite mixes long prompts of different lengths, so this needs a new one: a cold 1M prompt with eight streams running, then cold prompts of 10K, 40K and 200K. Record each time to first token and the longest gap between two tokens of a stream. Run the 10K one also after the long prompt has passed 524,288 tokens.

**Pass:** the mid-size prompts' first tokens and the longest gap fall as in the replay, and `screen` stays level.
