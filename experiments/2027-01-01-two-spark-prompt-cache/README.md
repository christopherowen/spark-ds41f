# Two Sparks: PyTorch's unused prompt memory goes back before the guard's limit

1 January 2027. Base: candidate 92 revision 10 (`bc1835f834b`). Shapes: `tp2-direct`, `tp2-switched`.

## Question

With 10,950 expert slots on two Sparks and a full context, the host's memory guard stopped the engine (limit 2 GiB). Who takes the memory, and can it come back?

## What takes it

Two starts of `tp2-rust-10950` ([record](../2027-01-01-rust-api-server/README.md)), `speed.py` and then `after.py` (three texts of a million tokens, a full context, short and long prompts). Lowest available memory on the head:

| | start 1 | start 2 |
|---|---:|---:|
| before the first request | 8.30 | 8.32 |
| after `speed.py` | 2.97 | 2.90 |
| after the full context | 2.35 | 2.09 |
| in the end | 1.97, stopped by the guard in the first short prompt | 2.03 |

GiB. Start 2 was recorded every five seconds (`/proc/meminfo`, `nvidia-smi`, each process). The GPU's part grew from 106.57 to 112.15 GiB, the processes' own memory by 0.9, and nothing else by more than 0.1:

| after | GPU, GiB |
|---|---:|
| start, and 85 short requests | 106.58 |
| 8 prompts of 1,184 tokens | 108.20 |
| 1 × 1,166 | 108.97 |
| 8 × 1,186 | 109.66 |
| 8 × 8,541 | 111.79 |
| 1 × 36,187, 4 × 35,696 | 111.79 |
| full context, short prompts | 112.15 |

PyTorch keeps every block that it once got from the driver. A prompt chunk of another length fits few of them and gets its own beside them. On one Spark `GlobalExpertSlotPool.prepare_memory` gives the unused blocks back when memory runs short. It is only for pools with `prefill_memory_slots`, which only one Spark has: on two Sparks nobody gave anything back.

## The one variable

`GlobalExpertSlotPool.watch_prompt_cache`, before each step where `prefill_memory_slots` is 0. It notes how much memory the prompt steps of each size have in use at most. If the next prompt step is not as long as the last one and could bring the available memory below the guard's limit plus 0.9 GiB, PyTorch's unused blocks go back first. The chunks of a long prompt have one length and keep theirs. Each rank decides for itself. No tensor's contents change, so the answers cannot.

## Commands

On dgx1, in a checkout of `exp/2027-01-01-candidate-92-rust-server` and under a hold, with `HOLDER` its holder:

    E=experiments/2027-01-01-rust-api-server
    MORE="$E/full.sh OUT/tp2-r11-cache-10950" $E/serve.sh tp2-r11-cache-10950 OUT

