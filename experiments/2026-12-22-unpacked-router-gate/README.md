# Keep the router gate unpacked

- Base commit: `1f6f773900f` (measured at `78092be4005` on candidate-88 image `r6`, `spark_ds41.tree = 94a4216b91c1`).
- One variable: `gate.pack_bf16 = False` (`VLLM_DS41_PACK_ROUTER_GATE=0`, `unpacked` / `unpacked-again`) vs 12-bit packed `gate.pack_bf16 = True` (`VLLM_DS41_PACK_ROUTER_GATE=1`, `packed-control`) in `TileLangGateRouter.__init__`.
- Status: **measured and dropped** (`unpacked-router-gate-r1`, 3-boot ABA on `tp4-ring`). Keep 12-bit packed router gate.

## Why

Every layer's router gate is stored in 12 bits and unpacked by the kernel that reads it. That was
tried once before and removed. `6643393299d` (2026-12-01) reverted the packed gate together with
its cooperative `route_partials` kernel after an A/B on the live three-node cluster:

- alone on a cold cache, packing saved 0.20 ms a step;
- live, it cost 0.38 to 0.54 ms, because the L2 prefetch already warms the gate
  (`experiments/2026-12-01-canonical-vllm-opt/README.md`).

`fbc159eb618` (2026-12-18, "TileLang r10") brought packing back inside a large bundle. No
isolated measurement of it was found.

The kernel has changed since (16-row tiles, 256 threads, exceptions handled first), so the old loss
may not carry over in full. Estimate: 0 to 0.5 ms of a 25 ms step, at any node count, since every
node holds the whole gate.

## Cost

3.93 MB a layer in place of 2.95 MB: about 42 MB more memory a node, and 1 MB more of each
layer's prefetch window. The values are the same bits, so the output cannot change.

## Checks to run

1. `pytest packages/spark_ds41/tests/kernels/moe/test_deepseek_v41_tilelang_router.py`. The new
   test fails on the base. The existing check in `test_deepseek_v41_tilelang_linear.py` could not
   see this: its stand-in gate has no router, and such a gate was never packed.
2. An image with this commit against `r6`, two boots each: `step_ms` at 1, 8 and 16 streams, and
   prefill at 32K and 128K. Judge it on serving, not on a cold-cache kernel benchmark. That
   benchmark is what misled the first attempt.
3. The determinism gate: output identical to `r6`.

**Pass:** the step is shorter at one stream by more than the spread between boots, and nothing is
slower elsewhere, prefill included.

## Results (`unpacked-router-gate-r1`, 2026-12-22, `tp4-ring`)

Commands:

- Container unit suite on `dgx1`: `pytest -v packages/spark_ds41/tests/kernels/moe/test_deepseek_v41_tilelang_router.py` inside `spark-ds41f:exp-candidate-88-performance-r6` (passed inside the `974`-test container batch).
- Live 3-boot ABA serving run on `dgx1..dgx4`:
  `python3 scripts/lab.py run --keep-open experiments/2026-12-22-unpacked-router-gate/screen.json`

Determinism (`determinism` + `--no-logprobs` `greedy`, `--wide`):

- All three boots (`unpacked`, `packed-control`, `unpacked-again`) matched `0/0` token and logprob diffs across `c8`, `staggered`, `mixed`, `cached`, `again`, and `mixed15` (`refs 7b4a6554e315 / 081f4dab4b46`).

Decode & cold prefill across all three boots (`A = unpacked`, `B = packed-control`, `A' = unpacked-again`):

| Metric | Boot 1 (`unpacked`) | Boot 2 (`packed-control`) | Boot 3 (`unpacked-again`) | `packed-control` vs `unpacked` |
| --- | ---: | ---: | ---: | ---: |
| `prose-c1` (`step_ms` / `tok/s`) | `25.48 ms` / `86.5` | **`25.37 ms` / `86.7`** | `25.50 ms` / `86.3` | `-0.4% step_ms` (`+0.3% ± 1.5% tok/s`, `same`) |
| `prose-c8` (`step_ms` / `tok/s`) | `31.38 ms` / `504.0` | **`31.03 ms` / `509.0`** | `31.42 ms` / `502.9` | `-1.1% step_ms` (`+1.0% ± 2.1% tok/s`, `same`) |
| `prose-c16` (`step_ms` / `tok/s`) | `39.55 ms` / `792.2` | **`39.26 ms` / `797.4`** | `39.49 ms` / `792.2` | `-0.7% step_ms` (`+0.7% ± 1.9% tok/s`, `same`) |
| `code-c1` (`step_ms` / `tok/s`) | `31.26 ms` / `133.8` | **`31.04 ms` / `134.8`** | `31.16 ms` / `134.2` | `-0.7% step_ms` (`+0.7% ± 2.0% tok/s`, `same`) |
| `code-c8` (`step_ms` / `tok/s`) | `41.47 ms` / `744.3` | **`41.24 ms` / `749.0`** | `41.53 ms` / `744.0` | `-0.6% step_ms` (`+0.6% ± 2.4% tok/s`, `same`) |
| `code-c16` (`step_ms` / `tok/s`) | `54.70 ms` / `1079.0` | `55.02 ms` / `1069.5` | `54.65 ms` / `1079.2` | `+0.6% step_ms` (`-0.9% ± 2.3% tok/s`, `same`) |
| `c1` distinct (12 prompts) `tok/s` | `115.6` | **`115.8`** | `115.3` | `+0.2% ± 19.3%` (`same`) |
| `c4 / c8 / c16` distinct `tok/s` | `163.2 / 212.8 / 290.9` | **`164.5 / 213.2 / 292.1`** | `162.3 / 213.0 / 290.3` | `+0.8% / +0.2% / +0.4%` (`same`) |
| Acceptance sweep paired `tok/s` | ref | `+0.3% ± 0.5%` | `-0.0% ± 0.3%` | `same` |
| Cold prefill `32,768` `tok/s` | `17,653.4` | **`17,761.6`** | `17,478.6` | `+0.6% ± 1.3%` (`same`) |
| Cold prefill `131,072` `tok/s` | `17,860.1` | **`18,161.5`** | `17,902.6` | **`+1.7% ± 1.5%` (`packed-control` faster)** |
| `dgx1` min `MemAvailable` (`GiB`) | `13.00` | `12.94` | `13.09` | `0.0 GiB` swap growth, `0.0 ms` thermal slowdown |

## Conclusion

**Drop `unpacked-router-gate` (`gate.pack_bf16 = False`); keep the 12-bit packed router gate (`VLLM_DS41_PACK_ROUTER_GATE=1`).**

With `l2_prefetch.next_mb = 15`, keeping each layer's router gate in 12 bits (`2.95 MB/layer` vs `3.93 MB/layer` unpacked BF16) leaves ~`1 MB` more of every layer's `15 MB` L2 prefetch window for downstream weights and saves ~`39 MB` of DRAM reads across the 40 MoE layers per step. Both `unpacked` boots had slightly longer `c1` / `c8` / `c16` steps than `packed-control` (`prose-c1` `25.48/25.50` vs `25.37 ms`; `code-c1` `31.26/31.16` vs `31.04 ms`) and lost `-1.7% ± 1.5%` on `131K` cold prefill (`17,860/17,903` vs `18,162 tok/s`), failing both halves of the pass rule. All `candidate-88` profiles retain `VLLM_DS41_PACK_ROUTER_GATE=1`.
