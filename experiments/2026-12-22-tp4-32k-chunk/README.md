# Re-evaluating 32K prefill chunks (`mnbt=32960, lptt=32768`) on `tp4-ring` with segmented anti-stall stack

**Status: measured across 3-boot ABA (`tp4-32k-chunk-r1` on `r5`), dropped — keep `18,624` (`18,432` threshold).** Base commit: `a387eedfabc`, on candidate-88's `r5` image (`sha256:74bcd796a3216c4e17e0ef82430a43c4d8a659c59b8a7a110e79f1b11bcd00b8`).

**One variable:** `tp4-ring` chunked-prefill batch size (`sizing.max_num_batched_tokens`: `18,624 -> 32,960`, deriving `--long-prefill-token-threshold 32768`, with `SPARKNET_ROCE_DIRECT_MESH_MB: 544 -> 960` so Zero-SM `DirectMesh` covers both 5-band `AB_FFN` exchange and `32,960`-row `allgather_many`).

## Why re-test now

`2026-12-15-sink-and-32k-chunk` rejected `32,768` on `candidate-84` before `prefill_layer_segments` existed because running 40 layers non-preemptibly froze concurrent decode for `2.87 s` and pushed short-probe TTFT during `131K` prefill to `1.89 s` p50 (`2.95 s` peak, above the `2.0 s` release SLO).

Since then, `candidate-88` (`r5`) has added:
1. **8-segment layer slicing (`boundaries: [2, 5, 8, 11, 14, 17, 20]`, `max_interleave_steps: 1`):** slices a `32,768`-token chunk (`~1.95 s` at `~16.8K tok/s`) into 3-layer pieces of `~240-290 ms` each;
2. **Single allocator flush per large prefill (`vLLM 0047`):** removes per-chunk `empty_cache()` stalls (`131K` drops from `8` chunks to `4`);
3. **Cached follow-up yield & shortest-prompt-first queue ordering (`db3e5253f94`, `ea967a5cd4d`);**
4. **Pure-TileLang `128x384` / `128x256` MoE + `AB_FFN` Half-A/B prefill:** at `32,768` tokens, `32768 * 6 / 384 = 512` routed rows/expert (`4.00` exact `128`-row tiles/expert vs `2.25` at `18,432`), while `AB_FFN` halves the per-half MoE buffer height to `16,480` rows.

## Pass criteria

1. **Stall & SLO gate (`stall-3`, `stall-11`, `stall-15`):** concurrent short-probe TTFT remains strictly below the `2.0 s` release SLO, with active decode p90 stall acceptable alongside the cold-prefill and 4x64K `admission` gain;
2. **Memory headroom gate (`dgx1..dgx4`):** `min MemAvailable` across boot, `c16`/`c32`, and `32K..1M` prefill stays safely above the `5.0 GiB` startup / `3.0 GiB` steady memguards (`>= 6.5 GiB` on `dgx1`);
3. **Cold prefill (`32K..1M`) & `admission`:** clear 2-boot speedup over `18K` (`18,624 / 18,432`) with `0` decode regression.

## Results (`tp4-32k-chunk-r1` on `r5`, 3-boot ABA: `chunk32k`, `control`, `chunk32k-again`)

- **Model parity (`128` prompts at `c=16`):** `128/128` greedy responses identical on both boots (`outputs_sha256: 638fc70409ad...`), `KL = 0.000e+00`, `perplexity = 1.27923 -> 1.27923 (+0.000%)`.
- **Real-text cold prefill (`32K..1M`, 3 repeats/point) — `32K` chunk is `5.2%–9.2%` slower at every length:**

| Context | `18K` `control` (`tok/s`) | `chunk32k` Boot 1 (`tok/s`) | `chunk32k-again` Boot 2 (`tok/s`) | Change (`sonar_table.py`) | Verdict |
|---:|---:|---:|---:|---:|---|
| `32,768` | **`16,213.3`** | `14,729.5` | `14,707.2` | **`-9.15% ± 4.16%`** (`repeat -0.15%`) | `worse` |
| `131,072` | **`16,622.8`** | `15,555.7` | `15,829.1` | **`-6.42% ± 7.10%`** (`repeat +1.76%`) | `same` (`-5.59%` 2-boot mean) |
| `262,144` | **`16,783.6`** | `15,849.3` | `15,842.9` | **`-5.57% ± 1.28%`** (`repeat -0.04%`) | `worse` |
| `524,288` | **`16,358.1`** | `15,472.0` | `15,516.6` | **`-5.42% ± 0.74%`** (`repeat +0.29%`) | `worse` |
| `1,000,000` | **`15,539.1`** | `14,737.5` | `14,782.2` | **`-5.16% ± 0.24%`** (`repeat +0.30%`) | `worse` |

- **Concurrent decode stalls & short-probe TTFT during `131K` prefill:**
  - `stall-3`: `18K` `control` decode ITL `p90 = 0.306 s`, probe TTFT `p50 = 0.551 s` (`max = 0.644 s`), `failed = 0` vs `chunk32k` `0.488 s` (`+59.1%` worse) / `0.638 s` (`max = 0.956 s`) on Boot 1, and `chunk32k-again` **`failed = 1`** (`p90 = 0.563 s`, `probe p50 = 0.651 s`) on Boot 2.
  - `stall-11`: `18K` `control` decode ITL `p90 = 0.373 s`, probe TTFT `p50 = 0.689 s` (`max = 0.758 s`) vs `chunk32k` `0.590 / 0.598 s` (`+58.3%` worse) and probe `0.932 / 0.884 s` (`+35.3%` worse; background prefill under 11 streams `8,347 -> 10,291 / 10,106 tok/s`).
  - `stall-15`: `18K` `control` decode ITL `p90 = 0.322 s` vs `chunk32k` `0.487 / 0.480 s` (`+51.1%` worse; background prefill under 15 streams `8,709 -> 10,434 / 10,476 tok/s`).
- **Memory headroom (`conditions.json`, `swap_growth_gib = 0.0` on all nodes):**
  - `dgx1` `min_available_gib`: **`12.04 GiB`** (`18K` `control`) vs `8.27 GiB` (`chunk32k`) and `8.16 GiB` (`chunk32k-again`).
  - `dgx2..dgx4` `min_available_gib`: `14.70–15.16 GiB` (`18K` `control`) vs `10.28–10.88 GiB` (`chunk32k`).
- **Mechanism & conclusion: drop `32K` chunks and keep `18,624` (`18,432` threshold).** At `18,432` rows, `moe_w2_l2_ticket_band`'s `18 MiB` FP32 ticket accumulator stays resident inside GB10's `24 MiB` L2 cache; at `32,960` rows it exceeds L2 and spills to DRAM, losing `5.2%–9.2%` across `32K..1M` cold prefill while increasing concurrent decode `p90` stalls by `51%–59%` and consuming `3.8 GiB` more UMA headroom on `dgx1`.
