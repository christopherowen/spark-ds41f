# A long prompt beside running answers: larger chunks, more pauses

- **Date:** 2026-12-29
- **Status:** unfinished. Sized by a replay and by calculation. No engine has run it, and the engine's code is unchanged: `switch.patch` is for the measurement only. What to do next is in `HANDOFF.md`
- **Base commit:** `aae0007ffbc` (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`, on rounds four to six `ac488f6223c`)
- **One variable:** how a prompt is cut while other requests are being answered: tokens a chunk, and layers between two pauses

## Question

On one Spark a prompt that is alone runs in chunks of 32,768 tokens. As soon as somebody else gets an answer the chunks have 8,192 (`scheduler.prefill_layer_segments.max_tokens` in `tp1.json`). Every chunk goes through layers 0 to 19 and
reads the experts again that the one before it pushed out. What does a larger chunk save, and what does the running answer lose?

**Why the limit is there.** It came on 26 December (`0ae8a745b7a`), because a chunk that pauses keeps about 0.2 MiB of GPU memory a token. Then this memory was missing. Now 563 expert slots give theirs while a chunk of 4,096 tokens or more runs
or is paused, as much for 8,192 tokens as for 32,768. So by the source the reason is gone. The boot has to show it: lowest free memory.

**On record** (`2026-12-26-vllm-0.36.0-r7`, before this week's changes): 57,876 tokens beside two chats took 85 to 87 s to the first token. The chats stood still 1.5 s at a time, at most 1.85 s.

## Replay (simulated)

`replay/beside_chunks.py`, 98,304 rows put together from recorded ones, 5,306 slots, one step of the answers in each pause (`runs/replay-base.txt`):

| chunk | pause every | experts the prompt reads, one prose answer | four prose answers | a step of the answers beside it misses | each of the ten steps after it |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,192 (today) | 3 layers | 51,664 | 54,244 | 50 / 126 | 33 / 144 |
| 16,384 | 3 | 28,397 | 29,543 | 45 / 121 | 43 / 97 |
| 16,384 | 2 | 28,408 | 29,392 | 46 / 113 | 47 / 109 |
| 32,768 | 3 | 15,809 | 15,482 | 43 / 112 | 41 / 105 |
| **32,768** | **2** | **15,756** | **15,346** | 42 / 110 | 38 / 111 |
| 32,768 | 1 | 15,623 | 15,164 | 42 / 104 | 46 / 97 |

- **A chunk reads 4,100 to 4,800 experts whatever its size,** because 8,192 rows already use 374 of 384 experts in the layer looked at and 32,768 rows 378. So the reads go with the number of chunks: 70% fewer with 32,768.
- **The answers miss no more** while the larger chunks run. In the ten steps after the prompt it goes both ways, over two recorded answers of each kind.

## Calculated times

`passes.py`, 98,304 tokens. Each range has two ends because it is not known what a pause costs beside the answers' own step: nothing more, or 0.3 s more, as the fourth of four prompts of 10,000 tokens suggests.

| chunk | pause every | first token of the prompt, one answer | steps of the answer a second | its usual gap | first token, four answers | their usual gap |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 (today) | 3 layers | 85 to 110 s | 0.8 to 1.0 | 1.0 to 1.3 s | 100 to 125 s | 1.2 to 1.5 s |
| 16,384 | 3 | 46 to 58 s | 0.7 to 0.9 | 1.1 to 1.4 s | 53 to 66 s | 1.3 to 1.6 s |
| 16,384 | 2 | 48 to 66 s | 0.9 to 1.3 | 0.8 to 1.1 s | 57 to 75 s | 0.9 to 1.2 s |
| 32,768 | 3 | 26 to 33 s | 0.6 to 0.8 | 1.2 to 1.5 s | 28 to 35 s | 1.3 to 1.6 s |
| **32,768** | **2** | **27 to 36 s** | 0.8 to 1.1 | **0.8 to 1.1 s** | **30 to 39 s** | **0.9 to 1.2 s** |
| 32,768 | 1 | 31 to 49 s | 1.2 to 2.0 | 0.5 to 0.8 s | 37 to 55 s | 0.6 to 0.9 s |

- **32,768 tokens and a pause every second layer comes out better than today in all of it:** the prompt starts about three times sooner, the answer gets as many steps a second meanwhile, and its usual gap is shorter. A layer of 8,192 rows
  waits for the drive about as long as one of 32,768 computes, 0.3 s. So the smaller chunk does not make the pauses shorter.
- **A pause after every layer** gives the answer 1.5 to 2 times today's steps, and the prompt still starts about twice as soon or better.
- **The longest pause does not change:** layers 20 to 39 of a prompt's last chunk run in one piece with every cut, 2 to 3 s calculated here, 4.6 to 4.7 s measured for a prompt that is alone. Pauses in those layers are a change of their own.
- **The model is too fast for the record:** it does not explain the 85 s of 26 December, which had half the tokens. Trust the ratio between the cuts more than the seconds.

**Four prompts of 10,000 tokens at once** are on record with 36.2 s to the last first token in five boots (three in one chunk, then the fourth), 51.7 s (two, one, one) and a disturbed 65.1 s. The fourth is cut at 8,192 tokens, since the
others are being answered by then, and its other 1,800 tokens take a pass of 40 layers for themselves. In one chunk it would start about 6 s sooner, calculated. How many of the four fall into the first chunk depends on when they arrive.

## The change, if the boot confirms it

`max_tokens` leaves `tp1.json`, the shape's pauses become every second layer or every layer, and the setting goes from the code: no other profile uses it. No switch stays.

## Rule, written before any run

- **Answers at temperature 0** are the same with every cut: the long prompt's, the short question's and the running answers', as far as they were read.
- **It stays** if the prompt's first token comes sooner in both rounds, the running answers get at least as many tokens a second meanwhile as today, and neither their median nor their longest gap grows beyond the spread of today's two rounds.
- **The short question** that arrives 3 s after the long prompt gets its first token no later than today.
- **The lowest free memory** stays above the profile's 2 GiB.
- Between a pause every second layer and every layer: the one with more tokens a second for prompt and answers together. If that is within the spread, the shorter gap.

## Cluster shapes

- **Acts on:** one Spark, both page sizes. It is the only shape with a limit.
- **Measured on:** nothing yet.
- **Two Sparks:** no limit there: chunks of 16,384 beside answers already, with a pause every third layer. More pauses would be a boot of their own.
- **Three and more Sparks:** no limit and no reads.

## How to run

The boot, about 25 minutes on one Spark in the r12 image: `HOLDER=NAME bash experiments/2026-12-29-prompt-chunks-beside-answers/boot.sh ~/beside/one HHMM`, in a checkout at `~/beside/repo`. One engine takes all cuts in turn (`beside.py`), forwards and backwards. Neither script has run yet.

The replays need the scripts of `2026-12-29-prompt-victims-last-step/replay`, `hotlist.py`, and the recordings kept on the storage machine in `~/spark-ds41f-recordings/2026-12-28-pair-counts-by-row`. All of it lies together in `~/chunks-beside` there: `python3 beside_chunks.py runs/rec-base 98304`.
