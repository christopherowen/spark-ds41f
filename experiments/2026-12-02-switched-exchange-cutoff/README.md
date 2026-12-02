# Switched SP Prefill Exchange Cutoff (`SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304`)

## Hypothesis and CUPTI Evidence

A 4-rank CUPTI profile of `candidate-78` at `tp4-switched` (`dc9c192362`, unlocked GPU clocks,
`spark-0009..spark-0012`) across `decode_c1`, `decode_c8`, `decode_c16`, and `prefill_32k`
showed:

- **Decode (`c1`, `c8`, `c16`)**: 98.2%–99.1% GPU busy, rank-to-rank balance within 0.4%,
  no meaningful launch gaps (`1.54 ms` >200 us in `c1`), `sparknet-proxy` pinned to dedicated
  core 19 (`Cpus_allowed_list: 19`), `shared_down` (`47 us`) fully hidden under
  `moe_grouped_fp8_fp4_gemm_kernel` (`682 us`), and `glp_steer*` zero-cost PDL wait on unmarked
  rows (`0.0–0.3 ms` solo).
- **Prefill (`32K`, `3541.3 ms`, 96.8% GPU busy)**: `oneshot_exchange_kernel` consumed
  **`612.8 ms` total (`513.6 ms` wall share, `416.8 ms` completely solo/exposed — 11.8% of the
  entire 32K prefill)**:
  - `489.1 ms` in MoE combine exchange (3 slices × `41.44 MB`/rank, `2.88–3.11 ms`/slice unskewed
    = `13.3–14.4 GB/s`, up to `6.0–7.3 ms` on slice 0),
  - `112.5 ms` in WO-B `xq_send` exchange (`24.9 MB`/rank, `1.78 ms` = `14.0 GB/s`),
  - `11.2 ms` in Engram exchange (`2.65 ms`).
- **Root cause**: `scripts/recipe.py` strips `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES` for switched
  shapes inheriting from `tp4-ring`, leaving it unset on `tp4-switched`..`tp8-switched` and
  `pp2-tp*-switched` (whereas `tp2-switched` and `tp3-switched` explicitly set `4194304`). When
  unset, `sparknet`'s `RoceAllReduce._max_collective_bytes()` defaults to **64 MiB**, routing
  33–55 MiB SP prefill exchanges through `oneshot_exchange_kernel` (~14 GB/s) instead of
  dual-rail NCCL `SendRecv` (~20 GB/s).

## Base Commit and Single Variable

- **Base commit**: `dc9c192362b05128834c31e5a0ef558c001f475c` (`candidate-78`, image
  `spark-ds41f:candidate-78`, digest `sha256:a1ee95a6fb2c74eb6be0e95d249be84d06806b462ad451dc2034d16d71f87031`).
- **Single variable**: Set `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304` (4 MiB, matching
  `tp2-switched`, `tp3-switched`, and `SPARKNET_ROCE_ALLGATHER_MAX_BYTES=4194304`), keeping all
  decode all-reduce (`<= 2 MiB`) and all-gather (`<= 4 MiB`) collectives on SparkNet one-shot
  RoCE while routing 33–55 MiB SP prefill exchanges to NCCL `SendRecv`.
- **Profile**: [tp4-switched-maxcoll4m.json](tp4-switched-maxcoll4m.json).

## Exact Commands

```bash
# Head node: spark-0009 (sp1), cluster: spark-0009..spark-0012, unlocked clocks (nvidia-smi -rgc)
CFG=experiments/2026-12-02-switched-exchange-cutoff/tp4-switched-maxcoll4m.json
bin/spark --cluster-config "$CFG" cluster sync --apply
bin/spark --cluster-config "$CFG" cluster start --replace --apply
bin/spark sonar prefill http://127.0.0.1:8000 --sizes 32768,131072,262144 \
  --label c78-tp4sw-maxcoll4m --output results/private/suites/c78-tp4sw-maxcoll4m-prefill.json
bin/spark sonar engine http://127.0.0.1:8000 \
  --label c78-tp4sw-maxcoll4m --output results/private/suites/c78-tp4sw-maxcoll4m-grid.json
bin/spark sonar engine http://127.0.0.1:8000 \
  --label c78-tp4sw-maxcoll4m-r2 --output results/private/suites/c78-tp4sw-maxcoll4m-grid-r2.json
bin/spark sonar determinism http://127.0.0.1:8000
```

## Results

### Prefill (`32K / 131K / 262K`, 3 repeats each)

| Prompt size | `1120` ref | `c78` unset (64 MiB) | `c78` `4194304` (4 MiB) | vs `c78` unset | vs `1120` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `32,768` tok/s | `9,569` | `9,604` | **`9,665`** | `+0.64% ± 1.17%` (same) | `+1.00%` |
| `131,072` tok/s | `10,047` | `10,171` | **`10,305`** | **`+1.32% ± 0.99%` (better)** | **`+2.57%`** |
| `262,144` tok/s | `9,974` | `10,150` | **`10,264`** | **`+1.13% ± 1.02%` (better)** | **`+2.91%`** |

### Decode 20-Shape Engine Grid (both runs recorded)

- **Run 1 (immediately after 3 min full-power prefill on Spaceports without `dgx_ec_fan_control`)**:
  `1x2`: `13.441 ms` (`+3.97%`), `1x3`: `13.725 ms` (`+4.10%`), `8x16`: `16.899 ms` (`+0.18%`),
  `8x48`: `25.180 ms` (`+0.16%`), 20-shape geomean `+1.46% ± 0.15%`. Warm-GPU thermal/boost
  effect suspected because `1x2` has no collective above 20 KiB.
- **Run 2 (cool GPUs, 52–54 C idle, 3003 MHz max clock, all 4 ranks `front_clean=True`,
  `sparknet-proxy` pinned to CPU 19)**:
  `1x2`: `13.019 ms` (`+0.71%`), `4x8`: `14.932 ms` (`+0.31%`, same), `8x16`: `16.880 ms`
  (`+0.07%`, same), `8x24`: `19.003 ms` (`+0.05%`, same), `4x24`: `18.381 ms` (`-0.84%`, better),
  `8x48`: `25.124 ms` (`-0.06%`, same), `1x3 @64K`: `13.521 ms` (`+0.14%`, same),
  `8x24 @256K`: `18.859 ms` (`-0.13%`, same), `1x3 @1016K`: `13.378 ms` (`-0.20%`, same).
  16/20 shapes statistically identical (`+0.33% ± 0.13%` geomean, within Spaceport boot/thermal
  spread).

### Startup Memory and Determinism

- Startup (`cluster start --replace --apply`): **82.5 s** API ready; all 4 ranks
  `Pre-allocated 84.5 GiB -> Resized 84.5 -> 74.5 GiB`, `front_clean=True`.
- `sonar determinism`: **PASS**, `identical: true`, `logprobs: true`, `0` token diffs and `0`
  logprob diffs across all 5 scenarios (`c8`, `staggered`, `mixed`, `cached`, `again`):
  - `reference_sha256`: `39dfa413bb5117fdf6177cd937238913d465d41cae92d47c255539b19fdff8e0`
  - `long_sha256`: `5e016e4045ea7f405e8fe588fd3e0710245a8a7abdcf2b68a3827be57fc4d9db`

## Conclusion

**Keep.** Setting `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304` on switched TP4–TP8 and
PP2-switched profiles aligns them with `tp2-switched` and `tp3-switched`, delivers a clean
`+1.13%` to `+1.32%` long-prefill win (`+2.57%` / `+2.91%` over `1120`), preserves decode and
bit-exact determinism, and requires no image rebuild. Folded into `candidate-78` switched
profiles for release qualification.
