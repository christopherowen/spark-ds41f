# NVIDIA driver `580.196.07` + kernel `7.0.0-1027-nvidia-64k` qualification

**Status: qualified and promoted as the `doctor` minimum kernel + driver floor (`>= 7.0.0-1027`, `>= 580.196.07`, `dgx-spark-memory-saver 0.4.2`).**

- **Base commit:** `4a931a407323242df3b20d749a490745ae3e10a1` (`exp/2026-12-25-vllm-0.36.0`, image `spark-ds41f:exp-vllm-0-36-0-r6`, `sha256:b4717ee807dec217b750d4eeb182e525e26dbaa483ee9cb87eab4a799f32ddad`).
- **One causal variable:** host kernel + NVIDIA open RM / UVM stack on `dgx1`–`dgx4`, holding the container image (`r6`), model (`DeepSeek-V4.1-Flash-1214` @ `8108c1f4`), profile (`experiments/2026-12-25-vllm-0.36.0/tp4-dev.json`), and corpus (`results/private/suites/1226-r6-tp4/1226-b1/model.json.gz`) identical:
  - **Control (`A`):** `7.0.0-1019-nvidia-64k` (`65536`-byte pages) + NVIDIA `580.178.04` + `dgx-spark-memory-saver 0.4.1`.
  - **Candidate (`B`):** `7.0.0-1027-nvidia-64k` (`65536`-byte pages) + NVIDIA `580.196.07` + `dgx-spark-memory-saver 0.4.2` (`srcversion: 4AD25EAE1E4F8884887585E`, `uvm_pack_sysmem_leaf_tables=Y`).

## 1. Single-GPU microkernel and bandwidth A/B on `dgx3` (`65536`-byte pages)

Measured on the exact same physical Spark (`dgx3`) inside `spark-ds41f:exp-vllm-0-36-0-r6` before (`receipts/probe-dgx3-580.178.04.json`) and after (`receipts/probe-dgx3-580.196.07.json`) upgrading `dgx3` from `7.0.0-1019-nvidia-64k` / `580.178.04` to `7.0.0-1027-nvidia-64k` / `580.196.07` (25 timed iterations per kernel after warmup):

| Microbenchmark (`dgx3`, 64 KiB pages, `r6`) | `580.178.04` (`1019`) | `580.196.07` (`1027`) | Change | Active power |
| --- | ---: | ---: | ---: | ---: |
| Cold `220 MiB` LPDDR5X STREAM read | `245.88 GB/s` | **`253.42 GB/s`** | **`+3.07%`** | — |
| `tilelang_mxfp8_18432x4096x5120` (prefill GEMM) | `12.1300 ± 0.0572 ms` (`63.73 TFLOPS`) | **`11.5125 ± 0.0558 ms` (`67.15 TFLOPS`)** | **`+5.37%` faster** | `29.55 W -> 59.42 W` |
| `cublas_bf16_18432x4096x5120` | `10.8070 ± 0.1315 ms` (`71.54 TFLOPS`) | **`10.6893 ± 0.0987 ms` (`72.32 TFLOPS`)** | **`+1.10%` faster** | `38.14 W -> 23.02 W` |
| `tilelang_mxfp8_wqb_4608x32768x1280` | `2.2894 ± 0.0475 ms` (`168.84 TFLOPS`) | `2.2965 ± 0.0469 ms` (`168.32 TFLOPS`) | `-0.31%` (within CI) | `37.82 W -> 66.71 W` |
| `tilelang_sparse_mla_extend_4608x32h` | `13.2369 ± 0.0398 ms` (`58.40 TFLOPS`) | `13.2574 ± 0.0471 ms` (`58.31 TFLOPS`) | `-0.15%` (within CI) | `51.85 W -> 51.89 W` |

Under `580.178.04`, large `18,432`-row TileLang MXFP8 prefill GEMMs drew only `29.55 W` (`63.73 TFLOPS`); `580.196.07` lifts that cap to `59.42 W` (`67.15 TFLOPS`, `+5.37%`) and raises cold STREAM read bandwidth by `+3.07%`.

## 2. Safe fleet upgrade procedure (`dgx1`–`dgx4`)

1. Repacked installed `580.178.04` and `7.0.0-1019-nvidia-64k` `.deb` archives on every node (`~/spark-lab/rollback-580.178.04/`) before upgrading.
2. Upgraded NVIDIA userland/kernel packages (`apt-get update && apt-get full-upgrade`), ran `sudo scripts/install-64k-kernel` and `scripts/install-memory-saver` (`dgx-spark-memory-saver 0.4.2`, `e44dce88f42e`, `srcversion=4AD25EAE1E4F8884887585E`), validated a one-shot `grub-reboot` on `dgx4` first, then rebooted `dgx1`–`dgx3`.
3. Verified all 4 ranks identical: `7.0.0-1027-nvidia-64k`, `PAGESIZE=65536`, `driver=580.196.07`, `uvm_pack_sysmem_leaf_tables=Y`, `/swap-64k.img` active, `governor=performance`.

## 3. Two-boot vs two-boot `tp4-ring` end-to-end A/B (`dgx1`–`dgx4`, `r6`)

Commands (`dgx1`, `--empty-kv-cache` on every boot):

```sh
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-dev.json cluster start --replace --empty-kv-cache --apply
python3 scripts/sonar_determinism.py http://10.0.1.71:8000 --tokens 192 --long-lines 700 --wide
python3 scripts/sonar_determinism.py http://10.0.1.71:8000 --tokens 192 --long-lines 700 --wide --no-logprobs
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-dev.json bench --suite release --compare none \
  --label 1226-drv07-b1 --corpus results/private/suites/1226-r6-tp4/1226-b1/model.json.gz \
  --output results/private/suites/1226-r6-tp4-drv07/1226-drv07-b1
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-dev.json bench --full \
  --compare manifests/benchmarks/2026-12-21-spark-ds41f-1221-tp4.json \
  --output results/private/bench/1226-r6-tp4-drv07-b1
# Repeat boot:
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-dev.json cluster start --replace --empty-kv-cache --apply
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-dev.json bench --suite release --compare none \
  --label 1226-drv07-b1-again --corpus results/private/suites/1226-r6-tp4/1226-b1/model.json.gz \
  --output results/private/suites/1226-r6-tp4-drv07/1226-drv07-b1-again
python3 scripts/sonar_table.py 1226-r6-tp4-drv07 1226-drv07-b1 results/private/suites/1226-r6-tp4/1226-b1 1226-drv07-b1-again
python3 scripts/sonar_table.py 1226-r6-tp4-drv07 1226-drv07-b1 manifests/suites/2026-12-21-spark-ds41f-1221-tp4 1226-drv07-b1-again
```

### Correctness & memory

- Wide `sonar_determinism.py` (with and without `--no-logprobs`): `6/6` scenarios passed (`0` token diffs, `0` logprob diffs), bit-identical digests to `580.178.04`.
- Post-startup `MemAvailable`: `dgx1` `10.1–10.5 GiB`, `dgx2`–`dgx4` `12.3–12.7 GiB`; `bench --full` `min MemAvailable` `8.7–12.0 GiB`, `0.0 GiB` swap growth.
- `bench --full` `131K` filler prefill rose from `17,751.7 tok/s` (`580.178.04`) to **`18,082.0 tok/s` (`+1.86%`)**.

### Two-boot Sonar `release` suite verdict table (`580.196.07` vs `580.178.04`, both on `r6`, and vs recorded `1221`)

| Metric | `580.178.04` (`b1 / b2`) | `580.196.07` (`b1 / b2`) | vs `580.178.04` (`±margin`) | vs `1221` (`±margin`) |
| --- | ---: | ---: | ---: | ---: |
| `grid`: decode geomean (20) | — | — | `-0.30% ± 0.34%` (`same`) | **`-2.79% ± 0.44%` (`better`)** |
| `c16`: decode tok/s, paired | `18.18 / 18.21` | `18.33 / 18.21` | **`+0.69% ± 0.51%` (`better`)** | **`+19.01% ± 0.80%` (`better`)** |
| `c16`: output tok/s | `291.1 / 291.0` | `294.3 / 292.5` | `+0.80% ± 1.03%` (`same`) | **`+21.29% ± 2.46%` (`better`)** |
| `c8`: decode tok/s, paired | `27.95 / 27.96` | `28.08 / 27.94` | `+0.43% ± 0.50%` (`same`) | **`+11.49% ± 0.86%` (`better`)** |
| `stall-11`: 131K prefill under decode | `8,539 / 8,481` | `8,578 / 8,519` | `+0.43% ± 1.91%` (`same`) | **`+11.64% ± 3.71%` (`better`)** |
| `stall-15`: 131K prefill under decode | `8,743 / 8,774` | `8,848 / 8,829` | `+0.96% ± 4.56%` (`same`) | **`+7.97% ± 3.90%` (`better`)** |
| `prefill` `32,768` tok/s | `16,154 / 16,489` | `16,302 / 16,231` | `-0.33% ± 8.72%` (`same`) | **`+15.94% ± 5.58%` (`better`)** |
| `prefill` `131,072` tok/s | `16,774 / 16,717` | `16,921 / 16,816` | `+0.74% ± 5.59%` (`same`) | **`+11.10% ± 3.06%` (`better`)** |
| `prefill` `262,144` tok/s | `16,812 / 16,788` | `16,975 / 16,908` | `+0.84% ± 2.74%` (`same`) | **`+11.69% ± 2.01%` (`better`)** |
| `prefill` `524,288` tok/s | `16,297 / 16,350` | `16,563 / 16,501` | `+1.28% ± 1.69%` (`same`) | **`+10.97% ± 1.57%` (`better`)** |
| `prefill` `1,000,000` tok/s | `15,492 / 15,537` | `15,728 / 15,673` | **`+1.20% ± 0.68%` (`better`)** | **`+10.55% ± 1.17%` (`better`)** |

## Conclusion

NVIDIA `580.196.07` + `7.0.0-1027-nvidia-64k` + `dgx-spark-memory-saver 0.4.2` delivers `+5.37%` faster raw `18,432`-row TileLang MXFP8 GEMMs, `+3.07%` higher LPDDR5X STREAM bandwidth, `+0.74%` to `+1.86%` faster end-to-end `tp4-ring` long-context prefill (`better` at `1M`), and `+0.69%` faster `c16` paired decode (`better`), with zero `worse` rows and bit-identical outputs. Because Ubuntu's archive also ships only `580.196.07` (`7.0.0-1027`), `config/kernel-trial.json`, `scripts/kernel_readiness.py`, and `bin/spark doctor` promote `7.0.0-1027-nvidia-64k` (4 KiB fallback `7.0.0-1027-nvidia`), NVIDIA `580.196.07`, and `dgx-spark-memory-saver 0.4.2` as both the qualified baseline and the minimum kernel + driver floor.
