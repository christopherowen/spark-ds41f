# One Spark: what a prompt of 1,024 to 4,095 tokens takes from the expert slots

Base: `1a89131b35f` (candidate 92 with the Rust API server, image `r11c`). Two faults, one commit each.

## Question

On dgx4 a prompt of about 1,160 tokens took 7.3 s to the first token, on dgx3 about 6.5 s. Is it the image, the node or the text, and what is the cause?

## Cause

The single times are not spread out. They are about 6.5 s or about 7.3 s (seconds, six prompts in a row, each new):

| Run | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| dgx3, Python server 1 | 7.32 | 6.35 | 6.50 | 6.52 | 6.53 | 6.60 |
| dgx3, Python server 2 | 7.32 | 6.35 | 6.49 | 6.50 | 6.59 | 6.51 |
| dgx3, Rust server 1 | 7.30 | 6.39 | 6.50 | 6.55 | 6.66 | 6.63 |
| dgx3, Rust server 2 | 7.30 | 6.41 | 6.54 | 6.49 | 6.59 | 6.61 |
| dgx4, Rust server | 7.34 | **7.35** | 6.78 | **7.33** | 6.72 | **7.47** |

The first prompt is slow everywhere: the slots still hold the experts of the short chats before it. On dgx4 every second one after it was slow too. The engine's log and the memory recording show why: prompts 1, 3 and 5 took the memory of 53 to 56 slots, prompts 2, 4 and 6 that of all 563 that can be lent, and those experts had to be read again.

**1. The place to cut was gone.** Such a prompt lends 900 MiB of the last slots. Their memory can only go from where a mapped part ends, and the return made one such place: 53 slots before the end. When not all slots got their memory back (5 of 53 stayed without), the next loan had to start 5 slots lower. No part ended there, so it went down to the only other place, 563 slots before the end. The return after that one made the right place again, so it happened every second time. Now eight more parts of eight slots end below the usual place.

**2. The reserve counted 1 GiB that is never used.** The slots leave room for what the engine and the API server still grow by, measured from their size at the end of the engine's start. The API server was taken to be the process that started the engine. With the Rust server that is the launcher, which holds 1 GiB until both are up and then gives it back (0069). So the slots left up to 1 GiB more free than they have to, for good, and that is why some stayed without memory. Now the Rust server itself is counted.

The fault in 1 is in candidate 92 with the Python server too, whenever memory is short. The one in 2 came with the Rust server.

## The variable

`packages/spark_ds41/spark_ds41/expert_slots/cache.py`, two commits. Nothing that is computed changes.

## Tests

`tests/test_prompt_memory.py`: one test per fault. Both fail without the change; with it all 76 tests of that file and of `test_expert_pool_prefill_plan.py` pass (dgx2, image `r11c`).

## Results

`speed.py`, one start each, image `r11c`, at the same time on two Sparks. Seconds to the first token of six prompts of 1,164 tokens in a row:

| Run | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| dgx4, Rust server, without (from above) | 7.34 | 7.35 | 6.78 | 7.33 | 6.72 | 7.47 |
| dgx4, with the two commits | 7.36 | 6.61 | 6.49 | 6.51 | 6.50 | 6.82 |
| dgx3, without, which never had it | 7.35 | 6.65 | 6.51 | 6.51 | 6.51 | 6.84 |

No slot stayed without its memory in the run with the change; the two nodes are now the same. The rest of that run, medians:

| Requests × prompt tokens | dgx4, with | dgx3, without |
|---|---:|---:|
| 1 × 55, first token, ms | 819 | 832 |
| 1 × 55, tokens per second | 22.94 | 22.89 |
| 8 × 55, tokens per second | 58.68 | 58.95 |
| 8 × 1,175, first token, s | 12.47 to 12.83, once 21.47 | 12.46 to 12.82 |
| 8 × 8,578 | 32.1 to 38.3 | 29.7 to 46.1 |
| 1 × 36,270 | 12.1 to 12.7 | 12.2 to 12.8 |
| 4 × 35,734 | 58.8, 59.1 | 58.7, 54.1 |
| lowest available memory, GiB | 3.34 | 3.57 |

The 21.47 s are another fault, a group of eight of which one got the first step alone ([record](../2027-01-01-rust-api-server/README.md), patch 0077).

## Commands

```
# answers and speed, one Spark, image r11c; the second with the two commits mounted
experiments/2027-01-01-rust-api-server/serve.sh tp1-r11 OUTDIR
experiments/2027-01-01-rust-api-server/serve.sh tp1-r11-loans OUTDIR
```
