# Pause a long prompt only for work that can use the pause

**Status: measured on 4-boot `stall-only` ABA, `3x admission`, and cold queue probes; `pause-only-for-work` kept in `candidate-88`, `tp4-segments-2` dropped.** Scheduler code only, no kernel or vLLM patch. Base commit: candidate-88 performance r4 (`e3dc0367d35`), evaluated on `r6` against `r5-control`.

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

## Results

### Gate 1 — Four-boot `stall-only` ABA (`pause-only-for-work-stall-r1`)
Ran `only-for-work` (`[2, 5, 8, 11, 14, 17, 20]`), `r5-control`, `segments-2` (every 2 layers), and `only-for-work-again` on `stall-only` (`131,072`-token prefill beside `3`, `11`, and `15` decode streams):

- **`pause-only-for-work` vs `r5-control`:** `Qualification passed.` `131K` prefill tok/s under decode stayed level (`stall-3`: `-1.93% ± 14.35%`, `stall-11`: `+1.41% ± 2.30%`, `stall-15`: `-0.08% ± 3.86%`; all `same`), while `short request TTFT p50` improved slightly (`0.571 -> 0.556 / 0.534 s` at `stall-3`, `0.681 -> 0.660 s` at `stall-11`) and `worst decode wait` at `stall-15` went from `0.816 -> 0.716 s`.
- **`tp4-segments-2.json` vs `r5-control` (dropped):** Cutting every 2 layers slightly smoothed `decode step mean` (`-14.6%` to `-17.3%`) without significantly improving `decode step p99`, while `131K` prefill tok/s under decode dropped **`-11.42%`** at `stall-3`, **`-15.37% ± 2.47%` (`worse`)** at `stall-11` (`8,218 -> 6,955 tok/s`), and **`-17.82% ± 4.13%` (`worse`)** at `stall-15`. Kept `[2, 5, 8, 11, 14, 17, 20]`.

### Gate 2 — Clean-boot `3x admission` and cold `short-behind-long` queue probe (`r6` vs `r5-control`)
- **`bin/spark bench --suites admission` (`3` repetitions per clean boot, `4x 63,595`-token prompts):**
  - `3/3` pass on both builds, `0` preemptions, `0.0 GiB` swap, bit-identical `output_sha256` across all 4 prompts (`fd851301322c680e`, `b0a814fee90dc7e7`, `8d813326a31e60dc`, `6479ffa14c016741`).
  - Ordered TTFTs improved on every repetition (`rep1` cold: `[5.01, 9.57, 14.34, 19.42] -> [4.89, 9.44, 14.25, 19.21] s`; `rep2`: `[3.84, 8.42, 13.19, 18.20] -> [3.54, 8.13, 12.92, 17.88] s`; `rep3`: `[3.69, 8.25, 13.06, 18.03] -> [3.62, 8.14, 12.94, 17.91] s`).
- **Cold `4x` long-prompt burst (`cache_salt` per round, `3` rounds):**
  - First-of-four median TTFT: `8.860 s` (`r5-control`) -> **`8.159 s`** (`r6`, **`-701 ms`, `-7.91%`**).
  - Later-three increment median mean: `8.194 s` (`r5-control`) -> **`7.874 s`** (`r6`, **`-320 ms`, `-3.90%`**).
  - Burst wall median: `33.443 s` (`r5-control`) -> **`31.627 s`** (`r6`, **`-1.816 s`, `-5.43%`**).
- **Short chat arriving `+0.25 s`, `+0.60 s`, `+1.10 s` behind two queued cold long prompts:**
  - Ran ahead of the second queued long prompt **`3/3` times** (`TTFT = 1.09 s`, `0.75 s`, `0.25 s` vs `long1 = 7.89 s`, `long2 = 15.55 s`; worst bounded wait `1.09 s`, well within the theoretical `2.3 s` bound).
- **Active streaming chat (`256` tokens) beside two queued cold long prompts:**
  - Pauses remained engaged (`p90 ITL = 0.210 s` vs `0.206 s`, `max ITL = 0.249 s` vs `0.257 s`), while `long1` and `long2` finished `352 ms` and `287 ms` earlier.

**Conclusion:** Keep `pause-only-for-work`; drop `tp4-segments-2.json`.
