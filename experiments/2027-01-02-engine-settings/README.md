# Settings of PyTorch and vLLM that we do not use

Base: candidate 92 with image r11j (`fdfe60bce68`). PyTorch 2.16.0.dev20261113+cu135, vLLM `770a0d5eab90` (v0.36.0). Status: under way.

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

What is unused and cannot go back has another cause, and the fix is in our code: [the allocator gap](https://github.com/christopherowen/spark-ds41f/tree/exp/2027-01-02-allocator-gap/experiments/2027-01-02-allocator-gap).

## Still to run

- The split limit and `graph_capture_record_stream_reuse` from the start (`tp1-start.json`), and `stream_interval` 1, 4 and 16.
- `cache_aware_admission_window` against our own order (`waiting.py`, `tp1-window.json`).
- `async_scheduling_depth` 3 on four and three Sparks (`tp4-depth3.json`, `tp3-depth3.json`).
