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

An image makes the same check before the vision tower is read: it takes 2.97 GiB for about a second, more than any prompt step.

## Results

Same pair of Sparks, same load, 10,950 slots. Lowest available memory while serving, GiB:

| | head | peer |
|---|---:|---:|
| without, start 1 | 1.97, stopped by the guard | 3.47 |
| without, start 2 | 2.03 | 3.57 |
| with | 4.07 | 4.08 |

The blocks went back eight times in the 13 minutes, 2.6 to 3.8 GiB each time, in 14 to 23 ms. That run did not have the check before images yet, nor images at the end.

| Requests × prompt tokens | without 1 | without 2 | with |
|---|---:|---:|---:|
| 1 × 55, first token, ms | 149.7 | 145.8 | 146.2 |
| 1 × 55, tokens per second | 46.43 | 46.52 | 46.34 |
| 8 × 55, first token | 350.8 | 352.4 | 353.4 |
| 8 × 55, tokens per second | 138.37 | 137.84 | 136.84 |
| 1 × 1,164 | 1,290 | 1,305 | 1,306 |
| 8 × 1,175 | 3,081 | 3,091 | 3,102 |
| 8 × 8,578 | 11,002 | 11,015 | 10,957 |
| 1 × 36,270 | 6,026 | 6,010 | 6,027 |
| 4 × 35,734 | 15,558 | 15,401 | 15,460 |
| 1 × 1,046,941 | 158,676 | 157,107 | 157,744 |

### 11,050 slots

Image `r11c`, which has both checks, on two pairs of Sparks. The load ends with images. Lowest available memory while serving, GiB:

| | head | peer |
|---|---:|---:|
| dgx1, dgx2 | 2.77 | 3.37 |
| dgx3, dgx4 | 3.30 | 3.18 |

Both stay above the 2.6 GiB we ask for, 2 GiB being the guard's limit. Candidate 92 therefore got 11,050 slots on two Sparks instead of 10,900.

**A later run went lower.** With the final image (`r11d`, the same slots and load) dgx1 fell to **2.30 GiB** and dgx2 to 3.27, in a prompt of 30,037 tokens between two groups of images. 2.77 GiB is therefore not the lowest point of 11,050 slots.

The check before a prompt step asks for too little room. A run that logs each step (branch `exp/2027-01-01-two-spark-memory-probe`, lowest 2.81 and 4.06 GiB) shows it. For steps of 13,653 to 16,384 rows that found few free blocks:

| | MiB |
|---|---:|
| in use at most during the step, which is what the check asks for | 1,792 to 1,974 |
| what PyTorch takes from the driver for it | 2,800 to 3,184 |
| what the node's available memory falls by, GiB | 2.4 to 3.4 |

The blocks that are free do not fit the sizes of the step, so PyTorch takes 1.0 to 1.2 GiB more than it uses. The check has to ask for what the driver gives.

| Requests × prompt tokens | dgx1, dgx2 | dgx3, dgx4 |
|---|---:|---:|
| 1 × 55, first token, ms | 144.3 | 145.8 |
| 1 × 55, tokens per second | 46.25 | 46.43 |
| 8 × 55, first token | 351.1 | 348.5 |
| 8 × 55, tokens per second | 137.38 | 136.79 |
| 1 × 1,164 | 1,268 | 1,282 |
| 8 × 1,175 | 3,034 | 3,054 |
| 8 × 8,578 | 10,822 | 10,990 |
| 1 × 36,270 | 6,024 | 6,022 |
| 4 × 35,734 | 15,443 | 15,439 |
| 1 × 1,046,941 | 157,439 | 157,849 |
| after it, tokens per second | 33.82 | 33.74 |

All 85 answers at temperature 0 are the same on both pairs, and the same as with 10,950 slots.

150 more slots are 1.4% more, and the speed is that of 10,950 within the spread of the runs, but for prompts of about 1,170 tokens, which are 1 to 3% faster.

A first version stopped the start: its method had the name of a field that the pool already has (`_prompt_need`). The package's own tests showed it, in 22 failures.

## Commands

On dgx1, in a checkout of `exp/2027-01-01-candidate-92-rust-server` and under a hold, with `HOLDER` its holder:

    E=experiments/2027-01-01-rust-api-server
    MORE="$E/full.sh OUT/tp2-r11-cache-10950" $E/serve.sh tp2-r11-cache-10950 OUT
    MORE="$E/full.sh OUT/tp2-r11-11050" $E/serve.sh tp2-r11-11050 OUT      # dgx1, dgx2; tp2b-r11-11050 on dgx3, dgx4

