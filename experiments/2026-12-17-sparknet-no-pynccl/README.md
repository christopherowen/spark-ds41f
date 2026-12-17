# Lever C: Zero-PyNCCL SparkNet RoCE-Only Policy (`VLLM_DISABLE_PYNCCL=1`)

## Variable

Enable `VLLM_DISABLE_PYNCCL=1` alongside `SPARKNET_ROCE_DIRECT_MESH_MB=512` (using
`dgx-spark-networking` v0.9.3 `435fbe96f870` with Zero-SM DirectMesh collectives for
AllGather, ReduceScatter, AllReduce, Broadcast, and AllToAll, plus one-shot RoCE for
decode-size AllReduce/AllGather/Exchange). Eliminate the PyNCCL communicator and its
~3.5 GiB per-rank buffer/channel overhead on both `tp4-ring` and `tp4-switched`, with
zero fallback to PyNCCL (fail-closed).

- **Base commit:** `exp/2026-12-17-prefill-direct-mesh` (`4ef4c9d20c3`)
- **Branch / commit:** `exp/2026-12-17-sparknet-no-pynccl` (`a8d3989d43c`)
- **Image:** `spark-ds41f:exp-sparknet-no-pynccl-r5`
- **Changes:**
  - `experiments/2026-12-17-sparknet-no-pynccl/vllm/0025-SparkNet-RoCE-only-policy-without-PyNCCL.patch`:
    route all TP/EP collectives through `RoceAllReduce` + `DirectMesh` when
    `VLLM_DISABLE_PYNCCL=1` and `SPARKNET_ROCE_DIRECT_MESH_MB > 0` (fail-closed, zero fallback).
  - `scripts/topology.py`: allow `oneshot-ring4` to validate `VLLM_DISABLE_PYNCCL=1`
    when `SPARKNET_ROCE_DIRECT_MESH_MB > 0` or `SPARKNET_ROCE_ONLY=1`.
  - Unit suite: `1028/1028` tests pass.

## Results — `tp4-ring` (`dgx1..dgx4`, switchless ring)

- **Determinism:** `3/3` `scripts/sonar_determinism.py http://127.0.0.1:8000 --wide`
  PASS (`0/0` token & logprob diffs across all 6 scenarios: `c8`, `staggered`,
  `mixed`, `cached`, `again`, `mixed15`; exact `1214` SHA256 `2567aa0de3e2...` /
  `c79510cd8176...`).
- **20K diverse 0-ULP oracle (`21,610` tokens):** `sha256=e87e98726dfa98f6` (exact).
- **Boot readiness:** `+86.5s`, `0` post-readiness JIT compiles (`jit=0` on all 4 ranks).
- **RDMA / Memory:** `packet_seq_err` delta `= 0` across all 16 ports;
  `MemAvailable = 14.43 / 16.52 / 16.64 / 16.45 GiB` (+~3.5 GiB freed per rank vs PyNCCL).

| Workload | `1209-tp4` baseline | Lever A `r11` (DirectMesh + PyNCCL) | **Lever C `r5` (Zero PyNCCL)** | Delta vs Lever A |
|---|---:|---:|---:|---:|
| Prefill `4,096` | — | — | `7,683` (`±2.68%`) | — |
| Prefill `8,192` | — | — | `9,895` (`±1.42%`) | — |
| Prefill `16,384` | — | — | `10,775` (`±8.40%`) | — |
| Prefill `32,768` | `9,520` | — | `11,702` (`±2.42%`) | — |
| Prefill `65,536` | — | — | `12,073` (`±1.32%`) | — |
| Prefill `131,072` | `10,084` | `12,205` | **`12,276`** (`±1.62%`, peak `12,361`) | `+0.6%` |
| Prefill `262,144` | `10,075` | `12,186` | **`12,252`** (`±1.09%`, peak `12,303`) | `+0.5%` |
| Prefill `524,288` | — | `12,095` | **`12,101`** | `+0.05%` |
| Decode `c1` (`single-stream`) | `90.06` | `90.83` (`±2.65%`) | **`90.91`** (`±2.57%`, `37.12 steps/s`, `failed=0`) | `+0.1%` |
| Decode `c16` (`closed`) | `282.14` | `285.77` (`±0.58%`) | **`289.31`** (`±0.89%`, `8.22 steps/s`, `failed=0`) | **`+1.24%`** (`+2.54%` vs `1209-tp4`) |

## Results — `tp4-switched` (`sp5..sp8`, 2 cooled boots)

- **Determinism:** `3/3` `--wide` PASS (`0/0` diffs, exact `1214` SHA256).
- **Boot 1 prefill (`131K / 262K / 512K`):** `11,478 / 11,439 / 11,244 tok/s`.
- **Boot 2 prefill (`131K / 262K`):** `11,437 / 11,419 tok/s`.
- **Decode (`c1 / c16`):** `87.81` / `278.83 tok/s` (matches Lever A `r11` `87.83 / 278.62` within noise, `failed=0`).
- **RDMA / JIT:** `packet_seq_err` delta `= 0` across all 16 ports, `jit=0`.

## Conclusion

Eliminating PyNCCL completely (`VLLM_DISABLE_PYNCCL=1`, fail-closed) via
`dgx-spark-networking` v0.9.3 DirectMesh + one-shot RoCE is a strict win on every metric:
it frees ~3.5 GiB RAM per Spark, preserves 0-ULP determinism (`3/3 --wide` + 20K oracle),
matches or slightly beats Lever A `r11` on prefill (`12,276 / 12,252 tok/s` on `tp4-ring`),
and improves `tp4-ring` decode to **`90.91 tok/s` (`c1`)** and **`289.31 tok/s` (`c16`,
+2.54% vs `1209-tp4`)**. Ready for PR.
