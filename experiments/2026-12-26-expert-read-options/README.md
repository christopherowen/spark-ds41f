# Read fewer experts from the drive

**Status: measured on `tp1`, two boots. A prompt of 116,869 tokens starts after 50 s, from 119 s; decode is 3 to 15% faster; answers are identical. Not promoted.** Base: `experiments/2026-12-25-vllm-0.36.0/tp1.json` (image `spark-ds41f:exp-vllm-0-36-0-r6`), with this branch's `spark_ds41` mounted over the image's.

## Hypothesis

One Spark holds 5,480 of the 15,360 experts, and its time goes to reading the rest. A long prompt runs in 4K chunks and each chunk reads most experts again: 1,241 GB for a prompt of 116,869 tokens. Fewer, larger chunks that keep the right experts should read far less, and the prompt should then be limited by the GPU and not by the drive.

## Intended delta

Each is a setting of the profile, and each is off or unchanged unless a shape sets it.

| Setting | What it does |
|---|---|
| `sizing.max_num_batched_tokens` (existing) | Larger prompt chunks: more rows share one read of each layer's missing experts. |
| `expert_offload.prefill_next_use` | While more of a prompt follows, the slots go to the experts whose layers run next and that the last chunk used, and the next layer's reads start before its routes are known. All chunks of a prompt but the last run layers 0 to 19 only, so the slots of layers 20 to 39 are free for it. |
| `expert_offload.prefill_scratch_in_slots` | The MoE scratch of a chunk of 1,024 rows or more lives in the memory of the last expert slots, which are returned at the next decode step. Without it, that memory is reserved for good. Needs `slot_memory` `"device"`. |
| `expert_offload.pair_eviction` (`experiments/2026-12-25-pair-eviction/`) | A decode step's victims also depend on which experts run together. |
| `scheduler.prefill_layer_segments.max_tokens` | The longest chunk that may pause between layers, and the longest chunk beside running decodes. A paused chunk holds about 0.2 MiB per token. 0 is no limit. |

One fix comes with them: collecting finished reads (`drain_ready_cqes`) no longer waits for copies of earlier ones.

Experts are already stored compactly (17.0 MiB per slot), so storage is unchanged.

## Quality and safety gates

- Which expert is read when, and where scratch lives, do not enter the arithmetic: outputs of single requests must be identical to the base's. Chunk size is the exception to check, since it changes the shapes the attention kernels see.
- Lowest `MemAvailable` above the 2 GiB floor of the memory guard, also when a long prompt arrives beside two decodes (`mixed.py`).
- `bin/spark doctor` accepts every arm.

## Arms

Each extends the one before it, so each adds one thing.

| Arm | Adds |
|---|---|
| `tp1-off` | the code only, every option off |
| `tp1-next-use` | `prefill_next_use` |
| `tp1-16k` | 16K chunks; KV cache 1.5 to 1.875 GiB, 5,480 to 5,200 slots |
| `tp1-16k-device` | slots in GPU memory |
| `tp1-16k-lend` | `prefill_scratch_in_slots` |
| `tp1-32k-device` | on `tp1-16k-device`: 32K chunks; KV cache 2.56 GiB, 5,020 slots |
| `tp1-32k-lend` | `prefill_scratch_in_slots` |
| `tp1-16k-all`, `tp1-32k-all` | on the `lend` arm: `pair_eviction` and `max_tokens` 8,192; the 16K arm has 5,320 slots |
| `tp1-evict` | on `tp1-off`: `pair_eviction` alone |

```bash
bin/spark --cluster-config experiments/2026-12-26-expert-read-options/<arm>.json cluster start --apply --replace --change-shape --empty-kv-cache --unqualified-shape
python3 experiments/2026-12-26-expert-read-options/client.py http://127.0.0.1:8000 <arm>.json   # decode, first token, prefill
python3 experiments/2026-12-26-expert-read-options/mixed.py http://127.0.0.1:8000 <arm>-mixed.json
```

`client.py` sends the same prompts to every arm at temperature 0: eight prose and eight code prompts one at a time, then four and eight at once, 256 tokens each, then four prompts of ordinary source text (26,144, 116,869, 28,714 and 112,384 tokens) with one output token. Every request has its own cache salt.

## Results

Greedy answers: all 54 decode answers of every arm (38 for the arms without the eight-request groups) are the base's, byte for byte.

### Choosing the arm

Base: `tp1.json` of `2026-12-25-vllm-0.36.0`, two boots on sp8. tok/s is the group's total, reads are per output token, first token is the mean.

| | Base b1 / b2 (sp8) | All off (sp8) | `evict` (sp8) | `16k-all` (sp7) | `32k-all` (sp7) |
|---|---:|---:|---:|---:|---:|
| prose, 1 stream, tok/s | 16.27 / 16.28 | 16.25 | 17.32 | 16.74 | 16.38 |
| code, 1 stream | 20.14 / 20.16 | 20.08 | 22.40 | 21.56 | 20.73 |
| prose, 4 streams | 23.76 / 23.46 | 24.17 | 26.88 | 25.52 | 23.81 |
| code, 4 streams | 21.41 / 21.39 | 21.27 | 26.69 | 24.73 | 22.45 |
| prose, 8 requests | 24.12 / 23.26 | | | 24.29 | 22.72 |
| code, 8 requests | 21.24 / 20.85 | | | 21.16 | 17.76 |
| reads, prose, 1 stream, MB | 582 / 582 | 581 | 517 | 536 | 569 |
| reads, code, 4 streams, MB | 609 / 610 | 619 | 497 | 534 | 589 |
| first token, prose, 1 stream, s | 1.98 / 1.99 | 1.99 | 2.07 | 2.13 | 2.24 |
| first token, code, 1 stream, s | 2.00 / 2.00 | 2.00 | 1.71 | 1.78 | 1.91 |
| first token, prose, 4 streams, s | 4.15 / 4.30 | 4.18 | 4.95 | 5.01 | 5.27 |
| first token, code, 4 streams, s | 4.35 / 4.25 | 4.40 | 4.59 | 4.74 | 4.69 |
| first token, 26,144 tokens, s | 31.62 / 31.77 | | | 18.82 | 14.53 |
| first token, 28,714 tokens, s | 32.60 / 32.74 | | | 17.26 | 13.66 |
| first token, 112,384 tokens, s | 107.97 / 108.66 | | | 45.97 | 41.98 |
| first token, 116,869 tokens, s | 117.85 / 119.62 | | | 49.64 | 42.54 |
| lowest `MemAvailable`, GiB | not recorded | 4.22 | | 4.09 | 2.80 |

- **Eviction** is the decode gain, and it needs slots: 32K chunks leave room for 5,020 slots, 8% fewer than the base, and keep little of the gain.
- **Eviction also delays the first token of short prompts at four streams**, by 0.3 to 0.7 s. The slots hold more of the last text's experts, so a new text reads more. Four answers of 256 tokens still finish sooner.
- **32K chunks** save another 4 to 7 s on the longest prompts, and leave 2.8 GiB, close to the memory guard's 2 GiB floor.

### The profile, `tp1.json`

The settings of `16k-all`, two boots (sp7, sp8), against the base's two (sp8). Decode in tok/s, first token in seconds.

| | Base b1 / b2 | `tp1.json` b1 / b2 | Change of the means |
|---|---:|---:|---:|
| prose, 1 stream | 16.27 / 16.28 | 16.84 / 16.77 | +3% |
| code, 1 stream | 20.14 / 20.16 | 21.61 / 21.51 | +7% |
| prose, 4 streams | 23.76 / 23.46 | 25.78 / 25.59 | +9% |
| code, 4 streams | 21.41 / 21.39 | 24.88 / 24.54 | +15% |
| prose, 8 requests | 24.12 / 23.26 | 24.78 / 24.64 | +4% |
| code, 8 requests | 21.24 / 20.85 | 21.55 / 21.66 | +3% |
| first token, prose, 1 stream | 1.98 / 1.99 | 2.12 / 2.13 | +7% |
| first token, code, 1 stream | 2.00 / 2.00 | 1.78 / 1.78 | -11% |
| first token, prose, 4 streams | 4.15 / 4.30 | 5.04 / 5.06 | +20% |
| first token, code, 4 streams | 4.35 / 4.25 | 4.71 / 4.74 | +10% |
| first token, 26,144 tokens | 31.62 / 31.77 | 18.82 / 18.63 | -41% |
| first token, 28,714 tokens | 32.60 / 32.74 | 17.25 / 17.28 | -47% |
| first token, 112,384 tokens | 107.97 / 108.66 | 46.03 / 46.16 | -57% |
| first token, 116,869 tokens | 117.85 / 119.62 | 49.59 / 49.74 | -58% |

A prompt of 57,876 tokens that arrives beside two chats (`mixed.py`), and 160-token answers after long prompts, each asked twice (`longtext.py`), against every option off (one boot, sp8):

| | All off | `tp1.json` b1 / b2 |
|---|---:|---:|
| the prompt's first token, s | 123.1 | 73.9 / 74.4 |
| longest pause of the chats, s | 7.9 | 8.1 / 8.1 |
| pauses beside the prompt | 103 | 54 / 54 |
| lowest `MemAvailable`, whole boot, GiB | 4.22 | 4.02 / 3.92 |
| answer after 8,776 tokens, s | 29.5, 27.3 | 24.0, 22.3 / 23.8, 22.2 |
| answer after 22,598 tokens, s | 40.4, 39.4 | 26.2, 25.5 / 26.1, 25.5 |
| answer after 43,400 tokens, s | 60.7, 60.6 | 32.7, 32.0 / 32.5, 32.0 |

All twelve long answers are the control's, byte for byte. The text of the chats beside the prompt was not compared.

### What each prefill option adds

Boots with a trace of every layer (`runs/traces/trace.patch`, not in the branch's code), sp7, first token in seconds. `runs/traces/`: the client's log, the lowest memory and one line per chunk. One boot per column entry, except that the first two `32k-lend` entries are two runs on one boot.

| Prompt tokens | Base (sp8) | `16k` | `16k-device` | `32k-lend` |
|---:|---:|---:|---:|---:|
| 26,144 | 31.6 / 31.8 | 20.2 | 19.9 / 20.0 | 16.0 / 16.0 / 16.0 |
| 28,714 | 32.6 / 32.7 | 18.2 | 16.9 / 17.3 | 13.9 / 13.8 / 13.9 |
| 112,384 | 108.0 / 108.7 | 50.3 | 44.1 / 45.0 | 40.7 / 40.7 / 41.4 |
| 116,869 | 117.9 / 119.6 | 54.4 | 48.4 / 49.1 | 41.9 / 41.8 / 42.7 |

- `32k-device` (32K chunks, nothing lent) read the first prompt in 16.1 s, and the memory guard stopped it at 1.39 GiB on the second. Lending the scratch frees 3.8 GiB at 32K.
- The first `16k` boot (`runs/traces/16k-x1.log`) took 24.4, 86.1, 30.3 and 110.5 s: its drive read slowly for the rest of that boot after a 42 GB image load. Rerun as above on the same node.
- Commits: `16k` and the first `16k-device` boot `0e43b642a0a`; the second `16k-device` boot and `32k-device` `cbca960e851`, which keeps reading ahead while the CPU waits for a layer's routes; the first `32k-lend` boot `a8c472195d6`; the last one `57bb118dfd0` with a staging ring of 1 GiB and a high-priority copy stream: no gain, so neither was kept.

### Open: copies that finish late

Copies from the staging ring into GPU slots do not finish while the GPU still has prompt work queued, although they run on a stream of their own: up to 310 ms. A program with the same kernels, pool and ring does not show it. More streams, more connections, stream priority, copies on the compute stream and another driver library do not change it. A separate memory-sync domain is untested. A ring with room for all copies removes the wait but not the time, so the drive is what counts.

## Tests

At `fd9ff7f4456` in the `r5` image (sp6): pool 46 passed, prefill plan 8 passed and 1 skipped (only GPU memory is lent), slots in GPU memory 17 and pinned 18, reader failures and settings 23; 1,353 host tests, 2 skipped. `tests/v1/core`: 67 failures, the same ones as at `cbca960e851`, before the scheduler setting; none is a test of these options. `bin/spark doctor` accepts every arm.

## Conclusion

- **`tp1.json`: keep.** Long prompts start 1.7 to 2.4 times sooner, decode is 3 to 15% faster, and no answer changed. Prompts read 1.9 to 3.1 times less from the drive.
- **The cost:** the first token of four short prose prompts at once comes 0.8 s later, from 4.2 to 5.0 s.
- **32K chunks: reject on `tp1`.** They give back most of the decode gain and leave too little memory.
- **Not promoted.** `config/cluster.json` is unchanged. The profile mounts this branch's `spark_ds41`, so a candidate that takes it needs an image with this code and no mount.
- **Not run:** `tp2-*`, `tp1-next-use` and `tp1-16k-lend` on their own.
