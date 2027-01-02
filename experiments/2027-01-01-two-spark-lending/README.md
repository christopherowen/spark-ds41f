# Two Sparks: memory for long prompts that holds experts in between

**Status, 1 January 2027:** taken into revision 11 of candidate 92, at first with 11,700 slots, since 2 January with 11,650, of which 400 lend: with 11,700 the heaviest load left 2.69, 2.67, 2.60 and 2.47 GiB in four runs, and we ask for 2.6. The final runs are in its README.

- **Base:** `9ae8b7aaf56`, revision 11 of candidate 92 (Rust API server, image `r11d`). **Branch:** `exp/2027-01-01-two-spark-lending`.
- **Why:** a user reported room for 11,400 half experts on two Sparks. Revision 11 has 11,050, and its lowest point was 2.30 GiB, under the 2.6 we ask for. So the question is which memory does nothing most of the time.
- **Idea:** one Spark has lent the last expert slots to long prompts since 2026-12-26 (`prefill_memory_slots`, `prefill_scratch_in_slots`). Nothing in the code ties it to one Spark, and two Sparks never used it.

## First start: 11,650 slots, 640 of them lend

Profile `../2027-01-01-rust-api-server/tp2-r11-lend.json`, code unchanged, dgx1 and dgx2. The checkout was switched by another script 18 s after the start, so `serve.sh` measured nothing. The engine was not touched by that, and `answers.py`, `speed.py` and `full.sh` then ran on it.

- **Memory after the start:** PyTorch holds 9.7 GiB instead of 12.3, because the prompt buffers and the scratch lie in the slots' memory.
- **Answers:** 84 of 85 are the same as with 11,050 slots. The other is a prompt of 36,300 tokens: same number, other words. It ran in one chunk of 36,300 rows instead of three, see below.
- **Lowest available memory:** 2.43 GiB on dgx1 and 4.14 on dgx2, with images. Before the images 3.60 and 5.08.

| | 11,050 slots, three starts | 11,650, 640 lend |
|---|---:|---:|
| 1 × 55 tokens, tokens per second | 46.21, 46.25 | 46.19 |
| 8 × 55 tokens, tokens per second | 137.85, 137.38 | 138.05 |
| First token, 1,046,941 tokens, s | 160.4, 157.4, 156.8 | **149.5** |
| First token, 710 to 3,732 tokens, s | 0.82 to 1.36 | 0.73 to 1.22, 2 to 12% sooner |
| First token, 4,406 tokens, s | 1.37, 1.36, 1.39 | **1.60** |
| First token, about 38,400 tokens, s | 6.50, 6.38, 6.39 | **6.93** |
| 64 tokens after the 4,406, tokens per second | 47.9, 48.4, 44.8 | **38.5** |
| 64 tokens after the 38,400, tokens per second | 41.3, 44.2, 41.8 | **32.9** |

The speed test says nothing about the value of more slots: its short prompts are so alike that 99.9% of the experts they use are in memory.

## What it showed

1. **The longer last chunk does not pay on two Sparks.** With `prefill_memory_slots` a prompt that is alone may end with a chunk of up to 45,056 tokens. For that about 2,000 slots give their memory, and a prompt of 38,400 tokens takes longer, not shorter. One Spark reads most experts of a layer again for each chunk and gains from one chunk less; two hold three of four. So `get_chunk_sizes` now gives longer chunks to one Spark only.
2. **PyTorch's blocks pile up in long steps, also where slots lend.** During 8 × 8,877 tokens the available memory fell from 7.4 to 3.8 GiB, by each chunk of another length. The check for it (`watch_prompt_cache`) ran only without lending. Now it runs before every long step.
3. **That check asked for too little.** It took what a step has in use at most (1.75 GiB for 16,384 rows), but PyTorch gets 2.7 to 3.1 GiB from the driver for it. It now counts that.
4. **Images had no room where slots lend.** The slots leave about 3.5 GiB, an image takes 3 and the guard stops the engine below 2. Now the last slots lend it, as to a prompt step.
5. **640 slots lend more than is needed.** In the full context 8.6 and 10.2 GiB stayed available. With 2 and 3, 400 should do.

## Next start: 11,700 slots, 400 of them lend

Profile `../2027-01-01-rust-api-server/tp2-r11-lend-11700.json`. During a long prompt 11,300 slots keep their experts, more than revision 11 has at any time.

- `answers.py`, `varied.py` (texts so different that the number of slots shows), `full.sh` and one image at an engine at rest.
- Then `varied.py` with revision 11, as the base.
- Then the drafter's experts in the same slots (`tp2-r11-lend-draft`): 384 half experts, 3.2 GiB, which two Sparks keep in memory all the time and one Spark does not.

**It goes in if** the answers are those of revision 11, the lowest point is 2.6 GiB or more on both nodes, and neither decode nor first tokens lose beyond the spread.

## Series 10: 11,700 slots, and one Spark with 5,963

2027-01-01, image r11d with this branch's files at `1f7b83cdca1`, dgx1+2, dgx3 and dgx4. Lowest memory available under load, without the last step, whose debugger takes more than 1 GiB itself:

| Profile | Slots | Lowest, GiB | Answers of 85 that differ |
|---|---|---|---|
| `tp2-r11-lend-11700` | 11,700, 400 lend | 2.69 and 4.06, up to the crash | 0, against 11,050 |
| `tp1-r11-images` | 5,903 | 3.60 | not asked |
| `tp1-r11-5963` | 5,963 | 3.29 | 0, against 5,903 |

One Spark with 5,963 slots decodes 23.10 tok/s alone and 58.92 with eight (5,903: 22.95 and 58.56); one run each.

**The engine ended on two Sparks at the first images** ("Copy range not fully allocated", in the copy of the embeddings into `inputs_embeds`). Images borrow 3 GiB, 361 of the 400 slots that lend. Two image steps in a row borrowed all 400. The long step after them found the slots as far down as it wanted them and did nothing more; but the buffers of a long step get their memory only when the slots are lowered for them, so they had none. One Spark passed because its slots lend more than images take. Now every long step sees to its buffers, whatever was lent before (`prepare_memory`); the test replays the sequence. That it was this sequence follows from the code and the sizes; the log does not show the loans.

`tp2-r11` and `tp2-r11-lend-draft` did not run: another task asked for the nodes.

## Series 11: the images on two Sparks, the drafter in the slots, one Spark with 6,003

Same image, this branch at `3734b8fedb0`. All loads ended; the full context's answer is the same in all runs.

| Profile | Slots | Lowest, GiB |
|---|---|---|
| `tp2-r11-lend-11700`, full and images | 11,700 | 2.67 and 4.08 |
| `tp2-r11-lend-draft`, varied, full and images | 12,080, the drafter's memory in them | **2.38** and 3.77 |
| `tp1-r11-images`, full and images | 5,903 | 3.32 |
| `tp1-r11-6003`, full and images | 6,003 | 3.17 |

With the drafter in the slots decoding is the same (one request +0.2 and +1.8%, four and eight 0.0 to -0.4%), the first token of short prompts comes 1 to 6% sooner, and decoding right after prompts of 1,500, 4,000 and 100,000 tokens is 7 to 11% slower (32 tokens each, two or four prompts). It leaves less than the 2.6 GiB we ask for. Not taken.

## One Spark: two of six groups of eight still start late

`tp1-r11` with the final image, dgx3, 2027-01-01 (`speed.py`, 8 × about 1,200 tokens at an idle engine): first token after 12.6, **19.3**, 12.5, **22.6**, 12.6 and 12.7 s. All eight requests of each group reached the server within 1 ms. In the two slow groups the first tokens lie 0.2 s apart, in the others 0.002 s, so the group did not run as one.

In both slow groups the server sent all eight requests within 0.9 and 0.15 ms, as in the fast ones. So the engine split them.

**Why the fix for it (0077) did nothing:** the size of the group never reached the code that waits for it. The Rust server sends it in `idle_burst_size` of the message (`EngineCoreRequest`). The engine's receiving thread makes a `Request` of the message, which has no such field, and queues it in a pair with its wave. The waiting code asked that pair, `getattr(req[1], "idle_burst_size", 0)`, and always got 0. So the engine never knew that more were to come: it waited until none had come for 0.4 ms, and only if it was idle. Our tests put objects into the queue that the engine never puts there, and passed. The same holds for the size that the Python server stamps (0014); its requests just came close enough together.

Found on 2027-01-01 because the line that the engine was to log for each group never appeared.

**The fix:** `preprocess_add_request` copies the size to the `Request`, and both readers take it from there, without a default that hides a mistake (`overlay/vllm/v1/engine/core.py`, `scheduler/burst.py`). With a size the engine waits for all announced requests, at most 250 ms, also while it still saves finished requests. The tests now send the engine's own message through its own decoder, receiving function and loop.

**Shown with an engine, and the split was somewhere else** (series 11, `bursts.py`, 18 groups of 8 × about 1,200 tokens on dgx3 and on dgx4, with this fix): 6 of 36 groups were still late, 20 to 22 s instead of 12. The engine's line for each group says why: in the 30 good ones 8 requests were announced, in the 6 late ones 2 or 3, and the engine had all that were announced. So the Rust server had sent the group in two parts.

**The cause:** the server closes a group when no request has arrived for 1 ms (0073). Requests that one client starts together arrive with larger gaps: in these 36 groups the largest gap was 0.1 to 3.1 ms, over 1 ms in 33 (time of the response in the server's log, less its latency). Most such groups stayed whole only because the others were still being rendered. The sentence above, that the server had sent all eight, was wrong: it went by when they reached the server.

Patch 0081 makes the wait go by what a split costs: 10 ms on one Spark, whose fastest first token takes several hundred milliseconds; otherwise 4 µs per token of the prompt, 1 to 5 ms, about 1% of the time such a prompt takes. Series 13 measures it. The size that the engine now gets is needed as well: groups with images came up to 29 ms apart to the engine, and it waited for them.

The first explanation here, a thread that reads experts at an idle engine and holds up the one that receives requests, does not fit: that log has no such reads between the groups.

### Series 12 and 13: shown with 0081

`bursts.py`, 18 groups of 8 × about 1,200 tokens per run, one after the other at an idle engine:

| | One Spark, dgx3 | One Spark, dgx4 | Two Sparks |
|---|---|---|---|
| Image r11d, without 0080 and 0081 (series 12) | 3 of 18 late | 5 of 18 late | not run |
| With 0080 only (series 11) | 6 of 36 on both | | not run |
| With 0080 and 0081 (series 13) | **0 of 18** | **0 of 18** | 0 of 18, as without 0081 |

On one Spark all 24 groups of the log were announced and taken as 8 of 8, and the last first token came after 12.0 to 12.8 s. A late group took 20 to 21.5 s.

The longer wait costs one request nothing that can be measured: on one Spark the first token of a short prompt came after 731 and 733 ms, on two after 141.1 ms (141.7 without 0081). On two Sparks the last first token of a group came after 2.996 s (2.971 without).

Lowest memory in series 13: 3.15 and 3.22 GiB with 6,003 slots on one Spark; 3.42 and 4.66 with 11,700 on two.

**Also in 0014:** the two lines that report the end of an idle time (`_report_idle(False)`) stood behind a `return` and never ran. They only feed the iteration log (`enable_logging_iteration_details`); they are back where vLLM has them.

## Series 15: where the answer stood still after a long prompt

`varied.py` on two Sparks, 11,700 slots with lending against 11,050 without (65 prompts of 9 lengths): the first token of short prompts came 10 to 17% sooner, and decoding was 1 to 8% faster at most lengths. But the 32 tokens right after a prompt of 4,000, 16,000, 40,000 and 100,000 tokens took longer: 12, 21, 8 and 3%.

`pause.py` shows why. Five prompts of each length, alone, the longest gap of each answer and the token after which it came:

| Prompt | 11,700 slots, 400 lend: longest gaps, ms | Next 31 tokens | 11,050 without: longest gaps, ms | Next 31 tokens |
|---|---|---:|---|---:|
| 300 | 181@47 61@64 132@67 68@75 109@31 | 0.715 s | 199@55 64@64 134@67 68@75 121@31 | 0.730 s |
| 4,000 | **145@4 142@4 177@4 159@4 157@4** | 0.788 s | 70@55 83@24 84@14 84@70 62@62 | 0.688 s |
| 16,000 | **158@3 176@4 162@3 153@3 164@3** | 0.826 s | 68@79 146@23 75@67 68@60 71@32 | 0.715 s |
| 40,000 | **161@4 160@4 166@4 197@4 159@4** | 0.864 s | 138@50 88@14 107@7 93@4 93@23 | 0.767 s |

The slots took their memory back at the fourth small step after the prompt. For that the engine waits for the GPU, empties PyTorch's cache and maps 3.3 GiB. One Spark has done the same since 2026-12-26.

**Now** (`exp/2027-01-01-idle-memory-return`) the memory comes back while nothing runs, after 0.25 s without a step, before the idle expert reads that fill the slots again. Only an answer that goes on for 256 steps gets it back in between: by then the pause costs about as much as the slots have saved. Two things follow from slots that stay lent longer:

- An image right after a long prompt finds all lending slots empty, while the prompt's buffers still hold their memory. The buffers now give up their ends first.
- A prompt of middle size in the same state first empties PyTorch's cache, so that its blocks do not come on top.

Nothing comes back between two steps of one prompt, since the buffers hold rows for its next chunk.
