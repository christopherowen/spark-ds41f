# `candidate-78` — Canonical `vllm-project/vllm` Rebase + `packages/spark_ds41` + TileLang `v0.1.16` + Event-Driven `sparknet` Proxy

## Summary

`candidate-78` promotes the canonical `vllm-project/vllm` rebase and optimization stack (developed and 2-boot `tp3-triangle` qualified in [`experiments/2026-12-01-canonical-vllm-opt/`](../../2026-12-01-canonical-vllm-opt/README.md)) into the standard release candidate layout and image tag (`spark-ds41f:candidate-78`), with documentation, attribution, and seam cleanup.

- **Base deployment commit**: `18fd762cde` (`spark-ds41f-1126` + onboarding/doctor/fan-control updates)
- **vLLM**: canonical `vllm-project/vllm` `de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3` (`cu135-nightly`, native CUDA 13.5.37, Python 3.14, PyTorch 2.16) + 9 thin seam patches ([`vllm/series`](vllm/series))
- **Runtime package**: in-repo `packages/spark_ds41` (`0.1.0`) standalone wheel containing all DeepSeek-V4.1 model code, TileLang kernels, DSpark + upgraded per-request `CopyDrafter`, direct `O_DIRECT` / `io_uring` checkpoint & Engram loaders (preserving required Apache-2.0 copyright notices on ported files), contiguous CUDA pool, display carve-out, and GLP steering
- **TileLang**: `tile-ai/tilelang` `v0.1.16` (`640fdcae3cd9`) + 14 patches ([`tilelang/series`](tilelang/series)), including `0013-avoid-ws-cp-async-mbarrier-double-arrive.patch` (re-enables warp-specialized `mxfp8_gemm` with `0/0/0/0` `compute-sanitizer` errors)
- **TileKernels**: `deepseek-ai/TileKernels` `2.0.0` (`66258df6175d`) + `patches/tile_kernels/series`
- **SparkNet**: `christopherowen/dgx-spark-networking` `v0.6.0` (`b01f350d061a`) + [`0001-roce-proxy-event-driven-futex-wakeup.patch`](sparknet/0001-roce-proxy-event-driven-futex-wakeup.patch) (`0.00/s` idle proxy wakeups with off-stream GPU-completion RoCE busy guard)
- **NCCL**: `NVIDIA/nccl` `v2.32.3-1` (`12df1a11afad`) + 4 switchless-ring patches ([`nccl/series`](nccl/series))
- **Image tag**: **`spark-ds41f:candidate-78`**

## Included Changes Over `spark-ds41f-1126`

1. **Canonical `vllm-project/vllm` rebase & `packages/spark_ds41` extraction**: replaces the 742-patch `local-inference-lab/vllm` stack with 9 thin seam patches on canonical `vllm-project/vllm` (`de7cf7f8cb5d`) and the standalone `packages/spark_ds41` wheel, on native CUDA 13.5 / PyTorch 2.16 / Python 3.14 (`vllm-openai:cu135-nightly`).
2. **Decode & prefill kernel improvements**: compact TP3 `shared_down` (`40` CTAs) + `M >= 16` / prefill MoE SwiGLU fusion, warp-specialized MXFP8 prefill GEMMs with TileLang `0013` mbarrier double-arrive fix, `mhc_finalize_norm` `write_bf16=False`, `indexer` LMEM/initcheck fixes, `PriorityCUDAGraph(keep_graph=False)` + FULL CUDA graph dedup + `VLLM_SHARE_PYNCCL_COMMS=1`, `l2_prefetch` decode-to-prefill reset.
3. **Upgraded strictly per-request `CopyDrafter`**: geometric survival yield, exact-length `int64` packed score, 8-stride 4-way set-associative GPU 8-gram hash index for `> 32K` prompts with 14-bit generation tagging (`entry = (gen << 17) | (a >> 3)`, eliminating 512 KiB slot-reuse zeroing), and zero-sync host skip below `32K`.
4. **Event-driven `sparknet` RoCE proxy (`0.00/s` idle wakeups)**: futex parking (`SPARKNET_ROCE_HOST_WAKE=1`) paired with an off-stream GPU-completion `g_host_busy` guard so active CUDA-graph RoCE latency is unchanged while idle CPU wakeups drop to `0.00/s`.
5. **Cleanup & naming pass**: removes dead `VLLM_PCIE_ALLREDUCE_BACKEND` seam flag, updates active docs (`AGENTS.md`, `CONTRIBUTING.md`, `docs/upstreams.md`, `docker/README.md`, `docker/Dockerfile`, `README.md`, `scripts/render_docs.py`) and comparative TileLang docstrings while preserving required Apache-2.0 notices on ported `direct_io/` and `engram_rows/` files.
6. **Post-`1126` PRs & issue fixes**:
   - **PR `#1332`**: MikroTik CRS812 lossless RoCE (RouterOS 7.23.5 PFC/ECN) documentation and site receipt (`docs/switched-fabric.md`, `experiments/2026-11-11-site-crs812-pfc-ecn/`).
   - **PR `#1336`**: `tp8-switched` 1 MiB RoCE one-shot allreduce cutoff (`SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=1048576`) + fast-core proxy affinity (`SPARKNET_ROCE_PROXY_CPU=fast`).
   - **PR `#1337`**: Configurable opt-in CED replay window (`VLLM_DS41_CED_REPLAY_WINDOW`, default `128`) decoupled from `CED_CUDAGRAPH_QUERY_LEN = 128`.
   - **PR `#1348`**: 4 KiB-page integrated UMA contiguous CUDA pool (`2 MiB` / order-9 floor on 4 KiB kernels, 64 KiB behavior unchanged).
   - **Issue `#1342`**: Map `reasoning_effort` (`"none"` / enabled) to both `enable_thinking` and DeepSeek's `thinking` template variable so `/v1/messages` `thinking: {"type": "disabled"}` works on both served names (streaming `/v1/messages` usage double-count from PR `#1338` is already fixed in canonical vLLM `de7cf7f8`).
   - **Issue `#1036`**: Fix Engram `engram_rows_step_kernel` SM-oversubscription deadlock via `atomicCAS` leader election (`ENGRAM_SYNC_CLAIMED`) + `READY` fast-path; wire `EngramDiskRows` `ids_timeout_s` (`SPARK_DS41F_ENGRAM_IDS_TIMEOUT_MS`, default `max(20s, 2 * rows_timeout)`) and raise default `SPARK_DS41F_ENGRAM_ROWS_TIMEOUT_MS` to `30000`; include `EngramDiskRows.failure()` diagnostics in `_roce_failure()` / `_collective_cause()`.
   - **Issue `#1271`**: Unpin `NCCL_IB_GID_INDEX` on all multi-node profiles in favor of address-based GID selection (`SPARKNET_ROCE_SUBNETS` + `NCCL_IB_ADDR_FAMILY=AF_INET` + `NCCL_IB_ROCE_VERSION_NUM=2`) and remove legacy `roce_gid_index` from `config/examples/nodes-switched*.json`.
7. **Switched qualification & CUPTI fixes**:
   - **Cold-boot RoCE proxy parking fix** (`vllm/0006-*.patch`): wrap `Worker.load_model()` in `_collective_cause(...)` so `engram.py:gather_sp_shards()` keeps the event-driven RoCE proxy active across long PyNCCL `all_gather` weight waits.
   - **Switched SP prefill exchange cutoff** ([`experiments/2026-12-02-switched-exchange-cutoff/`](../../2026-12-02-switched-exchange-cutoff/README.md)): set `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=4194304` on `tp4..tp8-switched` and `pp2-tp2..4-switched` (matching `tp2-switched` and `tp3-switched`), routing 33–55 MiB SP prefill exchanges from 14 GB/s `oneshot_exchange_kernel` to dual-rail NCCL (`+1.32%` at 131K, `+1.13%` at 262K; `+2.57%` / `+2.91%` vs `1120`; bit-exact determinism preserved).

## Qualification & Release `1202` Plan

- Prior 2-boot `tp3-triangle` qualification receipts (identical runtime code minus docstrings and dead `VLLM_PCIE_ALLREDUCE_BACKEND` env var) are archived in [`experiments/2026-12-01-canonical-vllm-opt/README.md`](../../2026-12-01-canonical-vllm-opt/README.md).
- Build `spark-ds41f:candidate-78`, run Linux repo unit suite + in-image tests + `compute-sanitizer` verification on `dgx4`.
- Qualify switched fabric on Spaceports (starting with one switched config for purely-best-ever verification, then full release `1202` matrix across `tp1`, `tp2-direct`, `tp3-triangle`, `tp4-ring`, `tp2..8-switched`, `pp2-tp2-ring`, `pp2-tp2..4-switched`).
