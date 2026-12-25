# Read the routed experts once for two prefill chunks

**Status: measured on `tp4-switched`, dropped.** Base commit: `9192e5d2e86` (`exp/2026-12-24-candidate-90`, control image `spark-ds41f:exp-candidate-90-r10g`).

**One variable:** how many prompt tokens share one pass over the routed experts' gate/up weights when a prompt has the engine to itself (`long_prefill_token_threshold = 32,768` with `shared_prefill_chunk_tokens = 16,384` and `kv_cache_memory_bytes` lowered from `16.5 GiB` to `13.5 GiB` on `tp4-switched`, vs `16,384` throughout and `16.5 GiB` KV pool on `r10g`).

## Why

In the r13w trace the gate/up pass (`ws_gate_up_96`) takes 10.6 ms a layer, 20 layers a chunk: 212 ms of a 1,050 ms chunk. For 18,368 rows it reads about 1.7 GB of activations and 1.13 GB of weights, about 267 GB/s, which is the memory limit. The weights are the same for every chunk. Reading them once for two chunks removes 0.57 GB a chunk and layer, at most 42 ms a chunk, **4%**.

A longer chunk alone does not get this. The down pass keeps one 1 KiB sum a row in L2, and 36,864 rows need 36 MiB of a 24 MiB cache.

## Change

- **Routed experts.** A call longer than 23,552 rows dispatches each half of its rows into its own tiles. The gate/up pass launches both halves' tiles expert by expert (`merged_tile_launches`), so an expert's weights stay in L2 for both. The down pass then runs once for each half and band, so its sums still fit.
- **Kernel.** `ws_gate_up_96` gains a `tile_launches` mode that reads its tile from the launch list. Without it the kernel computes what it did.
- **Scheduler.** `scheduler.shared_prefill_chunk_tokens` keeps candidate-90's prefill pause rules while giving a lone prompt (`num_running == 0` and nothing else waiting) `long_prefill_token_threshold` tokens a step and `shared_prefill_chunk_tokens` otherwise.

## Checks & exact commands (`sp1`–`sp4`, `tp4-switched-dev`)

1. **Bit-for-bit GPU kernel test (`bundles/paired-kernel-test/test_paired_gpu_bit_exact.py`):** Compiled `ws_gate_up_96` (`tile_launches` on and off) and `ws_down_96` on GB10 (`sp1`) and verified that one paired `run_routed_experts` call at `36,864` rows (`2 x 18,432`) and `32,768` rows (`2 x 16,384`) equals two separate half-size calls **bit for bit** (`torch.equal` true, `max_abs_diff = 0.0`), alongside `test_deepseek_v4_1_paired_expert_read.py` and `test_aligned_prefill_chunks.py` (`21/21` passed).
2. **Interleaved two-boot solo prefill and mid-step prompt arrival wait measurement against `r10g`:**

```bash
bin/spark --cluster-config <profile> cluster start --replace --empty-kv-cache --apply
bin/spark --cluster-config <profile> bench --suites prefill --prefill-text source \
  --prefill-sizes 131072,262144 --prefill-repeats 3 --compare none \
  --cool-below 54 --cool-timeout 60 --output <dir>
python3 experiments/2026-12-22-prefill-paired-expert-read/mid_step_wait_probe.py \
  http://127.0.0.1:8000 --out <mid-wait.json>
bin/spark --cluster-config <profile> cluster stop --remove --apply
```

`mid_step_wait_probe.py` starts a cold ~130,336-token solo prefill at `t = 0` in six fresh-salt rounds and sends a ~316-token short prompt at `delay_s in {0.25, 0.55, 0.85, 1.25, 2.25, 2.65}` s into the prefill.

## Runs (25 December 2026, `sp1`–`sp4`)

### Solo prefill throughput and memory

| Run | KV pool | 131K `prefill_tps` (mean ± CI95%, n=3) | 262K `prefill_tps` (mean ± CI95%, n=3) | Min `MemAvailable`, GiB (`spark-0009`..`0012`) |
|---|---:|---:|---:|---|
| `r10g` boot 1 | 16.5 GiB | `15,661.3 ± 1.63%` (TTFT 7.626 s) | `15,570.4 ± 2.52%` (TTFT 15.548 s) | `8.98, 11.43, 10.53, 11.43` |
| `r10g` boot 2 | 16.5 GiB | `15,660.4 ± 1.90%` (TTFT 7.623 s) | `15,636.3 ± 1.80%` (TTFT 15.482 s) | `9.22, 11.20, 10.49, 11.20` |
| Paired-read boot 1 | 13.5 GiB | `16,129.5 ± 2.36%` (`+2.99%`, TTFT 7.402 s) | `15,994.9 ± 2.08%` (`+2.51%`, TTFT 15.135 s) | `8.03, 10.15, 9.45, 10.37` |
| Paired-read boot 2 | 13.5 GiB | `16,007.6 ± 2.52%` (`+2.21%`, TTFT 7.456 s) | `15,968.9 ± 2.13%` (`+2.34%`, TTFT 15.159 s) | `8.46, 10.44, 9.77, 10.23` |

### Mid-step short-prompt arrival wait (`mid_step_wait_probe.py`, 6 staggered arrivals per boot)

| Run | Median `probe_ttft_s` | Mean `probe_ttft_s` | p90 `probe_ttft_s` | Max `probe_ttft_s` | Per-delay `probe_ttft_s` (`0.25, 0.55, 0.85, 1.25, 2.25, 2.65` s) |
|---|---:|---:|---:|---:|---|
| `r10g` boot 1 | 0.8115 s | 0.7328 s | 0.9362 s | 0.9752 s | `0.975, 0.694, 0.386, 0.936, 0.929, 0.476` |
| `r10g` boot 2 | 0.7503 s | 0.7213 s | 0.8996 s | 1.0748 s | `1.075, 0.668, 0.391, 0.900, 0.833, 0.462` |
| Paired-read boot 1 | **1.4891 s** | **1.4958 s** | **1.7609 s** | **2.0210 s** | `2.021, 1.597, 1.312, 0.903, 1.761, 1.381` |
| Paired-read boot 2 | **1.4951 s** | **1.5035 s** | **1.8256 s** | **2.0185 s** | `2.019, 1.627, 1.267, 0.920, 1.826, 1.363` |

## Conclusion

**Dropped.** The paired kernel is bit-exact on GB10 and speeds up solo 131K/262K prefill by `+2.2%` to `+3.0%` (`~0.19–0.22 s` at 131K, `~0.35–0.38 s` at 262K), but fails the mid-step arrival gate: a short prompt arriving during an unsegmented `32,768`-token solo step waits **`1.49–1.50 s` median and `2.02 s` max** against **`0.75–0.81 s` median and `0.98–1.07 s` max** on `r10g` (nearly `2x` longer), while also costing `3 GiB` of KV pool (`16.5 -> 13.5 GiB`) and `0.8–1.1 GiB` lower `min MemAvailable` across ranks.
