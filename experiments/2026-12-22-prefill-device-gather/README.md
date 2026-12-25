# Read gathered prefill activations from device memory

**Status: measured on `tp4-switched`, dropped.** Base commit: `9192e5d2e86` (`exp/2026-12-24-candidate-90`, control image `spark-ds41f:exp-candidate-90-r10g`).

**One variable:** where the experts read the gathered MXFP8 rows in the prefill overlap (copied once into preallocated device scratch vs read in place from DirectMesh's registered `mmap` slab).

## Why

The overlap gathers each layer's activations inside DirectMesh's slab, which is `mmap` memory registered with CUDA. The shared experts and the routed W1/W3 kernel then read those rows in place. W1/W3 reads a row once for each expert tile it is routed to and once per column block, so a row is read many times and written once.

SparkNet's own comment says the registered slab keeps full GPU L2 caching. If that holds for these kernels, this change only adds a copy and loses. If the slab still costs something on repeated reads, one copy into device memory pays for itself.

## Change

- The gather itself is unchanged, in place in the slab.
- After each half arrives, its values and scales are copied once into the overlap's existing device scratch. The shared experts and the routed experts read that copy.
- Routing weights and indices are read once, so they stay in the slab.

The copy is about 97 MB a layer at 18,432 rows of 5,120 values. No memory is added: the scratch is already allocated.

## Checks & exact commands (`sp1`–`sp4`, `tp4-switched-dev`)

- Single-GPU / package tests inside `spark-ds41f:exp-candidate-90-r10g`: `201/201` passed (`test_deepseek_v4_1_sp_prefill.py` including `test_overlapped_experts_read_device_rows`, plus SP/prefill kernel tests).
- Interleaved two-boot prefill measurement against `r10g`, starting each boot from an empty KV cache with uniform `--cool-below 54 --cool-timeout 60` (`0.0 ms` thermal slowdown on all four GPUs):

```bash
bin/spark --cluster-config <profile> cluster start --replace --empty-kv-cache --apply
bin/spark --cluster-config <profile> bench --suites prefill --prefill-text source \
  --prefill-sizes 131072,262144 --prefill-repeats 3 --compare none \
  --cool-below 54 --cool-timeout 60 --output <dir>
bin/spark --cluster-config <profile> cluster stop --remove --apply
```

## Runs (25 December 2026, `sp1`–`sp4`)

| Run | 131K `prefill_tps` (mean ± CI95%, n=3) | 131K mean TTFT, s | 262K `prefill_tps` (mean ± CI95%, n=3) | 262K mean TTFT, s | Min `MemAvailable`, GiB (`spark-0009`..`0012`) |
|---|---:|---:|---:|---:|---|
| `r10g` boot 1 | `15,661.3 ± 1.63%` | 7.626 | `15,570.4 ± 2.52%` | 15.548 | `8.98, 11.43, 10.53, 11.43` |
| `r10g` boot 2 | `15,660.4 ± 1.90%` | 7.623 | `15,636.3 ± 1.80%` | 15.482 | `9.22, 11.20, 10.49, 11.20` |
| Device-gather boot 1 | `15,167.0 ± 1.85%` (`-3.16%`) | 7.871 | `15,135.2 ± 1.93%` (`-2.99%`) | 15.994 | `9.44, 11.56, 10.81, 11.50` |
| Device-gather boot 2 | `15,214.0 ± 4.03%` (`-2.85%`) | 7.847 | `15,155.0 ± 2.58%` (`-2.87%`) | 15.974 | `9.60, 11.45, 10.69, 11.37` |

Swap growth was `0.0 GiB` and thermal slowdown was `0.0 ms` across all four nodes on every run.

## Conclusion

**Dropped.** Both 131K and 262K prefill ran `2.9%` to `3.2%` slower (`+0.22–0.25 s` at 131K, `+0.45–0.49 s` at 262K) across both boots. DirectMesh's CUDA-registered `mmap` slab already gets full GPU L2 reuse on GB10 unified memory, so staging ~97 MB/layer into device scratch only pays an extra copy.
