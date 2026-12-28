# 5,640 GPU-device expert slots on 64 KiB `tp1` and separate `tp1-4k` profile

**Status: measured, 2026-12-28; taken into candidate-91 r7 (`tp1.json` = 5,640 slots on 64 KiB; `tp1-4k.json` = 5,472 slots on 4 KiB).** Base commit: `13490b6d917` (candidate-91 r6). Testbed: `dgx4` (`7.0.0-1027-nvidia-64k` + `dgx-spark-memory-saver 0.4.2`).

## Motivation

After `experiments/2026-12-28-prompt-buffers` (`body-4k`) returned the two 671.4 MiB prompt workspaces between long prompts (`prefill_memory_slots = 526`), `tp1` at `5,472` GPU-device expert slots (`16.78 MiB`/slot) finished 120K-token prefills with **`3.69–3.80 GiB`** lowest `MemAvailable` on stock 4 KiB-page kernels (`display_carveout_weights = false`), versus **`6.10–6.80 GiB`** lowest `MemAvailable` on 64 KiB-page kernels with `dgx-spark-memory-saver` (`display_carveout_weights = true`, which places ~`2.9 GiB` of static weights in the display carve-out).

Like `tp3-triangle` (64 KiB) and `tp3-triangle-4k` (4 KiB), splitting `tp1` (64 KiB + `memory-saver`) from `tp1-4k` (stock 4 KiB without `memory-saver`) lets 64 KiB nodes convert that extra `~3.0 GiB` of headroom into **`+168` resident GPU-device expert slots (`5,472 -> 5,640`, `+2.75 GiB`)** while keeping 4 KiB nodes at their verified `5,472`-slot peak without kernel/carve-out warnings.

**One variable:** `expert_offload.global_slots` `5,472` (`slots5472`) vs `5,640` (`slots5640`) on 64 KiB `dgx4`, keeping `prefill_memory_slots = 526`, `max_num_seqs = 8`, and `max_num_batched_tokens = 32816` unchanged.

## Commands

Four fresh `--empty-kv-cache` boots in `A1 -> B1 -> B2 -> A2` order (`slots5472-1`, `slots5640-1`, `slots5640-2`, `slots5472-2`) running `experiments/2026-12-28-prompt-buffers/client.py`:

```bash
bin/spark --cluster-config PROFILE cluster start --replace --apply
python3 experiments/2026-12-28-prompt-buffers/client.py http://127.0.0.1:8000 OUT/client.json c1,c4,short,prefill,mid,again
bin/spark --cluster-config PROFILE cluster stop --apply
```

## Results

Every temperature-0 request matched by SHA-256 across all boots (`0` errors, `0` `"stay without memory"` log warnings, `0.0 GiB` swap). Lowest `MemAvailable` across all 30K/58K/120K prompt and concurrent decode steps stayed at **`3.13–3.27 GiB`** on `slots5640` (comfortably above `tp1`'s `2.0 GiB` steady memguard).

| Boot | Arm (`global_slots`) | `prose-c1` | `code-c1` | `prose-c4` | `code-c4` | `prompt-30k` decode (TTFT, NVMe) | `prompt-120k` decode (TTFT, NVMe) | `code-again` | `mid` before / after | `mid-c4` before / after | Lowest `MemAvailable` (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- | --- | ---: |
| `slots5472-1` | `5,472` | 17.50 | 21.49 | 26.41 | 29.55 | 15.12 (`16.33 s`, `191.4 GB`) | 14.89 (`41.57 s`, `354.4 GB`) | 23.32 | 17.71 / 18.76 | 33.56 / 35.02 | 6.10 |
| `slots5640-1` | **`5,640`** | **17.70** | **21.97** | **27.28** | **30.92** | **15.50** (`16.28 s`, `188.7 GB`) | **15.79** (`40.92 s`, `343.6 GB`) | **23.71** | **18.10 / 19.08** | **33.99 / 36.50** | **3.13** |
| `slots5640-2` | **`5,640`** | **17.65** | **21.95** | **27.33** | **30.45** | **15.16** (`16.22 s`, `192.8 GB`) | **15.87** (`40.75 s`, `342.8 GB`) | **23.69** | **18.12 / 19.12** | **34.33 / 36.33** | **3.27** |
| `slots5472-2` | `5,472` | 17.54 | 21.49 | 26.33 | 29.44 | 14.45 (`16.27 s`, `194.8 GB`) | 15.29 (`41.56 s`, `353.9 GB`) | 23.38 | —* | —* | 6.71 |
| **Mean change** | **`5,640` vs `5,472`** | **+0.88%** | **+2.19%** | **+3.55%** | **+4.03%** | **+3.68%** (`-0.3%` TTFT) | **+4.90%** (**`-1.76%` TTFT**, `-10.9 GB`) | **+1.50%** | **+2.26% / +1.81%** | **+1.79% / +4.00%** | — |

*\*`slots5472-2` ran `c1,c4,short,prefill,again` as the final bracket arm; `slots5472-1` and both `slots5640` boots ran the full `c1,c4,short,prefill,mid,again` set.*

## Conclusion

**Taken into `candidate-91` (`r7`):**

- `experiments/2026-12-27-candidate-91/tp1.json` (+ `tp1-dev.json`): primary 64 KiB + `memory-saver` profile (`7.0.0-1027-nvidia-64k`, `page_size = 65536`, `memory_saver_required = true`, `display_carveout_weights = true`, `global_slots = 5640`, `prefill_memory_slots = 526`).
- `experiments/2026-12-27-candidate-91/tp1-4k.json` (+ `tp1-4k-dev.json`): stock 4 KiB-page kernel profile extending `tp1.json` (`7.0.0-1027-nvidia`, `page_size = 4096`, `memory_saver_required = false`, `display_carveout_weights = false`, `global_slots = 5472`, `prefill_memory_slots = 526`).
