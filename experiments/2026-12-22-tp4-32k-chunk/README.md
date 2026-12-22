# Re-evaluating 32K prefill chunks (`mnbt=32960, lptt=32768`) on `tp4-ring` with segmented anti-stall stack

**Status: prepared on `r5`; ready for 2-boot stall + prefill + memory screen.**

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
