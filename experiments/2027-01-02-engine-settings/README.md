# Settings of PyTorch and vLLM that we do not use

Base: candidate 92 with image r11j (`fdfe60bce68`). PyTorch 2.16.0.dev20261113+cu135, vLLM `770a0d5eab90` (v0.36.0). Status: done. One setting is worth having, and only in our own form: waiting prompts ordered by what the cache leaves of them.

## Question

Is there a setting of PyTorch's allocator or of vLLM's scheduler that gives time or memory without a cost, or for a cost that is worth it?

## PyTorch's allocator, changed while the engine runs

`settings.py` with `tp1-alloc.json` and `tp2-alloc.json`, 2 January (`results/44`). Each arm is 25 prompts of 33 to 1,177 tokens with eight answer tokens. The answers were identical in all arms.
Two Sparks ran the arms forward and then backward as far as `split32`, which stopped the engine in the second pass: `large_segment_size_mb` of the arm before was still set, and
PyTorch then refuses a split limit below 128. That is the order of this test, not a fault of the product. One Spark ran seven arms once, until the time limit.

| Setting | Two Sparks: first token | kept | One Spark: first token | kept |
|---|---:|---:|---:|---:|
| `garbage_collection_threshold:0.6` (ours) | 631 to 644 ms | 221 MiB | 4,488 to 4,524 ms | 298 to 304 MiB |
| none | the same | 221 | the same | the same |
| `roundup_power2_divisions` 4 and 8 | the same | 221 | the same | the same |
| `max_split_size_mb:32` | the same | 253 | the same | 390 |
| `large_segment_size_mb:128` | the same | 221 | the same | the same |
| memory limit of 400 MiB above the start | the same | 221 | the same | the same |
| the limit with the threshold | the same | 205 | not run | |

**The threshold does nothing today.** PyTorch looks at it only when the process has a memory limit, and we set none.

## The same allocations again, with long prompts in them

`replay.py` asks the real allocator for what the engine asked, in the same order: 178,000 allocations on one Spark and 161,000 on two, with prompts of up to 40,000 tokens. Without the engine's own
returns, so this is what a setting alone keeps. MiB kept at the end, which is also the most:

| Setting | One Spark | Two Sparks |
|---|---:|---:|
| `garbage_collection_threshold:0.6` (ours) | 9,034 | 5,046 |
| `roundup_power2_divisions:2` | 10,032 | 5,344 |
| `roundup_power2_divisions:4` | 9,444 | 5,438 |
| `roundup_power2_divisions:8` | 8,984 | 5,248 |
| `roundup_power2_divisions:16` | 8,862 | 5,076 |
| `max_split_size_mb:32` | 25,354 | 9,244 |
| `max_split_size_mb:64` | 86,834 | 14,014 |
| `max_split_size_mb:128` | no result: the run ended without a line | 16,442 |
| `large_segment_size_mb` 64, 128 and 256 | 9,034 | 5,046 |
| rounding 4 with split 64 | 21,652 | 6,198 |

The calls took 0.33 to 0.49 s in all without a split limit, and up to 2.7 s with one.

- **A split limit is harmful.** Large free blocks may then not be divided, so each new length of a prompt gets a new block.
- Rounding keeps at best 2% less on one Spark and nothing less on two.
- No setting replaces our own returns: with any of them 9 and 5 GiB would stay. The engine gives the blocks back when the memory is needed, and then 0.15 to 0.2 GiB stay.

What is unused and cannot go back has another cause: small buffers of ours that stay and hold a large block each
([the allocator gap](https://github.com/christopherowen/spark-ds41f/tree/exp/2027-01-02-allocator-gap/experiments/2027-01-02-allocator-gap)).

### From the start of the engine

`tp1-start.json`: `max_split_size_mb:32` and `graph_capture_record_stream_reuse` before the first allocation (`results/48`). The recorded graphs' pool still has 90 MiB unused, so stream
reuse gives nothing. The ordinary pool has 65 MiB unused after the start, about 199 without the split limit, but that limit is the harmful one above.

## vLLM: in which order waiting prompts start (`cache_aware_admission_window`)

One Spark, `waiting.py`: 24 requests for 8 seats, half of them go on with a conversation that is in the cache, three rounds; then 32 that arrive one a second. Window 16 with
threshold 0 (`tp1-window.json`) against our own order, two starts each, on swapped nodes. Seconds, means of the rounds:

| | Our order | vLLM's window | |
|---|---:|---:|---:|
| 24 at once: first token, mean of all | 54.0 | 37.8 | -30% |
| those with a cached beginning | 53.5 | 12.2 | -77% |
| new ones | 54.4 | 63.3 | +16% |
| all over after | 104.3 | 111.7 | +7% |
| 32, one a second: first token, mean of all | 57.5, 57.8 | 34.4, 36.3 | -39% |
| the last first token | 117.6, 118.4 | 112.6, 115.0 | |
| all over after | 148.9, 149.6 | 144.0, 145.9 | |

Our order is meant to run the prompt first that has the least left to read, and did not here: it took the cached part off only for prompts longer than a chunk (32,768 tokens on one
Spark), and let a later prompt pass only for as long as four Sparks would need. vLLM's window has no such limit at all: a new prompt can be passed again and again. So we correct our order
instead ([cached first](https://github.com/christopherowen/spark-ds41f/tree/exp/2027-01-02-cached-first/experiments/2027-01-02-cached-first)).

## vLLM: one more step prepared ahead (`async_scheduling_depth` 3)

Four Sparks, two starts each, in the order 2, 3, 3, 2:

| | 2 (ours) | 3 |
|---|---:|---:|
| 1 x 55 tokens, first token, ms | 86.5, 84.9 | 108.7, 111.2 |
| 8 x 55 tokens, first token, ms | 158 | 190 |
| 8 x 1,213 tokens, first token, ms | 885, 891 | 937, 927 |
| 1 x 55 tokens, decode, tok/s | 88.02, 88.12 | 88.33, 88.57 |
| 8 x 55 tokens, decode, tok/s | 256.1, 257.0 | 258.3, 256.9 |
| decode after 4,000 tokens, tok/s | 99.4, 100.2 | 108.4, 110.3 |
| decode after 100,000 tokens, tok/s | 87.2, 87.1 | 90.2, 90.5 |

**Rejected:** every first token comes 20 to 50 ms later, for 0.4% in the usual case. Longer prompts decode 3 to 9% faster with it, which is worth a look of its own: the gain is
there without the later first token if only the steps after the first tokens were prepared further ahead. Not run on three Sparks.

Answers: 82 of 85 have the same text in both starts with 3 as with 2. The three others are requests to `lite`, which accepts close guesses, and are alike in both starts.

## vLLM: text in larger pieces (`stream_interval`)

One Spark, eight answers of 200 tokens, two rounds: 30.5 to 31.0 s with 1, 4 and 16 (34.9 in the very first round), the first token at the same time, identical answers. Only the pieces get
coarser: one every 190 ms, 570 ms and 2,100 ms. **No gain, stays at 1.**

## What follows

- `garbage_collection_threshold` can leave the profiles: it does nothing.
- The order of waiting prompts is corrected in our own code.
- Everything else stays as it is.
