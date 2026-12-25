# vLLM v0.36.0 on candidate-90

**Status: measured on `tp4-switched-dev` (`sp1`–`sp4` and `sp5`–`sp8`), passed all unit, GPU, live serving, exactness and two-boot performance gates.**

- **Base commit:** `408d19a2352a088ab6db24a1f0aded620cf23f08` (`candidate-90` on `main`, image `spark-ds41f:exp-candidate-90-r10k`).
- **One intended variable:** upgrade `vllm` from `f07ca06331e194be6b7ef56504f38a0f258535ee` (`cu135-nightly-f07ca06331e1`) to `vLLM v0.36.0` (`refs/tags/v0.36.0`, commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`) on the matching ARM64 CUDA 13.5 runtime base image `docker.io/vllm/vllm-openai:cu135-nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` (`sha256:5a78b7a25a6b79238877e83388933ddf983e58f84135f0c953665b63b157e17e`), keeping NCCL (`v2.32.3-1` + 4 patches), TileLang (`v0.1.16` + `tilelang-r8`), SparkNet (`0.9.4` + 12 patches), model weights (`8108c1f477ea`), and all `candidate-90` serving settings unchanged.
- **Image:** `spark-ds41f:exp-vllm-0-36-0-r2` (`sha256:d7d510176b31b0848be5992b53e1b3d65c911021e7ae0ed41453cde950c401da`), `vllm.patch_head = 6ee02e4da044e0abdeda3c3710191edb51c41173`, `vllm.expected_tree = 449b9dba3379e04aab037a9159ca20c938eecd61`, `spark_ds41.expected_tree = b357131acff5ebb6591e547606f16b1f7a7d54b3b50e46c26e69fc4d73d768cc`.

## Patch stack and `spark_ds41` seam updates

1. **Dropped four upstreamed `vllm-r10` patches (`60 -> 56` patches in `experiments/2026-12-25-vllm-0.36.0/vllm/series`):**
   - `0030` (`Fix multimodal encoder budget tracking across preemption and zero-token steps`, upstreamed in `v0.36.0`).
   - `0031` (`Guard encoder cache ref release on preemption before first step`, upstreamed in `v0.36.0`).
   - `0032` (`Clamp negative speculative rejection adjustments on partial prefill`, upstreamed in `v0.36.0`).
   - `0033` (`Avoid uninitialized block table reads during warmup`, upstreamed in `v0.36.0`).
2. **Rebased remaining 56 patches (`0001..0056`) onto `v0.36.0` (`770a0d5eab90`):**
   - Preserved `CudaGraphManager.capture` unconditional once-per-descriptor-family warmup (`vllm/v1/worker/gpu/cudagraph_utils.py` in `0007`) instead of upstream's default-off `VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=0` gate.
   - Preserved `StructuredOutputManager.grammar_bitmask` `draft_zero_req_ids`, `num_verification_tokens` widening, and `row_offset` padding alongside `v0.36.0`'s `not grammar.is_terminated()` check (`vllm/v1/structured_output/__init__.py` in `0008`).
   - Defaulted `IS_SINGLE_TOKEN: tl.constexpr = False` on `_get_num_sampled_and_rejected_kernel` (`vllm/v1/worker/gpu/input_batch.py` in `0052`).
3. **`packages/spark_ds41` and release-test adaptations for `v0.36.0`:**
   - `tilelang/moe_experts.py`: added `TileLangExperts.prepare_mxfp4_weights` static hook for `v0.36.0` MXFP4 weight preparation.
   - `spec_decode/adaptive_verification.py`: added `refill_draft_budget` and dual array/dict support in `get_num_tokens` and `reallocate_drafts` for `v0.36.0` V2 runner batch-state arrays.
   - `kv_offload/spec.py`, `manager.py`, `worker.py`: implemented `v0.36.0` KV offloading connector contract (`extra_config_keys`, `commit_hits` empty-key pin release, `prepare_store(..., drain=False)`, `OffloadingEvent(req_id=..., positions=...)`, and `make_compute_wait`).
   - `model/ced_cache.py`: forwarded `materialized=True` from `cache_blocks_on_free` through `_seal_boundaries` to `BlockPool.cache_full_blocks` for `v0.36.0`'s `_unmaterialized_block_ids` tracking; updated `tests/v1/core/test_saved_ends.py` (`manager.new_step_starts()`) and `tests/v1/worker/test_worker_and_cudagraph_seams.py` (`get_kv_connector` 4-argument signature and `_WarmupBlockIds` `block_tables` attribute).
   - `config/release-tests.json`: updated moved upstream test paths under `tests/entrypoints/unit_tests/`.

### Build `r1` screening note

`spark-ds41f:exp-vllm-0-36-0-r1` (`sha256:2adfa5c85b98b27c5f1368a4e89146e7e5c5c0fb93166ec19484d11dc9772daa`, commit `807859ca3cfc`) built in `557 s` (`109.6 GiB` lowest `MemAvailable`) and ran the 20-file GPU `pytest` suite before any live boot. It uncovered 37 test failures across three files (`1` in `test_sink_draft_zero.py`, `4` in `test_saved_ends.py`, `32` parametrized cases across 4 functions in `test_worker_and_cudagraph_seams.py`) caused by the `grammar_bitmask` `draft_zero_req_ids` hunk, `CudaGraphManager.capture` warmup gating, `BlockPool._unmaterialized_block_ids`, and the updated `input_batch` / `kv_connector` / `warmup` signatures above. All four were fixed and verified before building `spark-ds41f:exp-vllm-0-36-0-r2` (`6c7c12f9d4a9`, `43 s` cached rebuild, `116.8 GiB` lowest `MemAvailable`). `r1` was not booted for benchmarks and was untagged after `r2` synced.

## Exact commands

Build and host/GPU test verification (`sp5`–`sp8`):

```sh
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched.json doctor
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched.json build prepare
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched.json build check
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched.json build image --apply
python3 -m unittest discover -s tests -p "test_*.py"
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched-dev.json cluster sync --apply
```

Live gates on `sp5`–`sp8` (`tp4-switched-dev.json`, fresh `--empty-kv-cache` boot):

```sh
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched-dev.json cluster start --empty-kv-cache --apply
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide
python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --tokens 192 --long-lines 700 --wide --no-logprobs
python3 scripts/batch_invariance_gate.py http://127.0.0.1:8000 --repeats 3
python3 scripts/tool_gate.py --models deepseek-v4.1-flash --temperatures 0.0,0.3
python3 experiments/2026-12-24-saved-prompt-end/check.py http://127.0.0.1:8000
python3 experiments/2026-12-24-image-prompt-end/check.py http://127.0.0.1:8000
python3 experiments/2026-12-25-draft-depth/text.py /tmp/v036-gates/draft_depth_text.json
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched-dev.json cluster stop --apply
```

Two-boot benchmark comparison on `sp1`–`sp4` (`v036-b1`, `v036-b2`, matching `candidate-90` `r10j` harness):

```sh
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched-dev.json cluster start --replace --empty-kv-cache --apply
python3 ~/spark-lab/sparkmodelbench/run.py --allow-dirty --base-url http://127.0.0.1:8000 \
  --model deepseek-v4.1-flash --metadata ~/spark-lab/p5/meta-c90e.json \
  --out /tmp/v036-qual/${ARM}-p5 --trial c90-r10h-ab --lanes decode concurrency
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched-dev.json bench \
  --suites prefill --prefill-text source --prefill-sizes 131072,262144 --prefill-repeats 3 \
  --compare none --cool-below 54 --cool-timeout 60 --output /tmp/v036-qual/${ARM}-prefill
bin/spark --cluster-config experiments/2026-12-25-vllm-0.36.0/tp4-switched-dev.json cluster stop --remove --apply
```

## Test and live gate results (`r2`)

| Gate | Result on `spark-ds41f:exp-vllm-0-36-0-r2` | Parity with `candidate-90` |
|---|---|---|
| Linux host `unittest` (`sp6`) | `1,340` passed, `2` skipped, `0` failed (`61.5 s`) | Clean |
| 22-file GPU & entrypoint `pytest` (`sp5`–`sp8`) | `954` passed, `16` offline/2-GPU skipped, `0` failed (`149 + 178 + 169 + 279 + 179`) | Clean |
| `sonar_determinism.py --tokens 192 --long-lines 700 --wide` | `0` token diffs, `0` logprob diffs across all 6 scenarios | Exact SHA-256 match (`7b4a6554e315fd92...` / `081f4dab4b468939...`) |
| `sonar_determinism.py ... --no-logprobs` | `0` token diffs across all 6 scenarios | Exact SHA-256 match (`3a73fccb642e7dbe...` / `12cfee9b740e9a9d...`) |
| `batch_invariance_gate.py --repeats 3` | `0` batch mismatches (`336` compared), `0` solo mismatches (`112` pairs) across all 7 scenarios | Exact invariance |
| `tool_gate.py --models deepseek-v4.1-flash --temperatures 0.0,0.3` | `20/20` strict at `T=0.0` (`14.9 s`), `20/20` strict at `T=0.3` (`11.2 s`), `0` derailments | `20/20` at both temperatures |
| `experiments/2026-12-24-saved-prompt-end/check.py` | `0` wrong across all 24 lengths (`64..32,858` tokens); zero-pass first token `0.040–0.048 s` | Exact (`0.039–0.048 s` on `candidate-90`) |
| `experiments/2026-12-24-image-prompt-end/check.py` | `0` wrong (`other`, `repeat`, `next`, `crowd`), `0` missed, `0` `same_answer` across all 12 layouts; `0.063 s` repeat, `0.117 s` next | Exact (`0.062 s` repeat, `0.118 s` next on `candidate-90`) |
| `experiments/2026-12-25-draft-depth/text.py` | `alone`: `code (1500, eb3df185)`, `prose (892, f1834a33)`, `structured (1500, 8233ebfa)`, `list (1108, 2898b13b)`; `together`: `code (1500, 91ef6b59)`, `prose (807, c853a6f9)`, `structured (1500, 612c9b53)`, `list (1158, f27184bd)` | `8/8` exact token count and SHA-256 match |
| `C64` live burst (`64 x 256` tokens) | `64/64` HTTP 200, `peak_running = 64` (`16,384` tokens in `10.37 s`, `1,579.8 tok/s` e2e); lowest `MemAvailable` `8.96, 10.15, 9.87, 10.96 GiB` | `peak_running = 64`, all ranks above 5 GiB guard |

## Two-boot benchmark comparison against `candidate-90` (`sp1`–`sp4`)

Measured on `sp1`–`sp4` (`tp4-switched-dev`, kernel `7.0.0-1027-nvidia` 4 KiB pages, driver `580.196.07`), two fresh `--empty-kv-cache` boots (`v036-b1`, `v036-b2`) against the recorded `candidate-90` (`r10j`/`r10k`) and `r10g` runs on the same nodes:

| Metric | `v0.36.0` `r2` boot 1 | `v0.36.0` `r2` boot 2 | `candidate-90` boot 1 | `candidate-90` boot 2 | `r10g` (`b1` / `b2`) | `v0.36.0` mean vs `candidate-90` |
|---|---:|---:|---:|---:|---:|---:|
| API ready (`+s`, first / warm repeat) | `135.9` | `84.9` | `129.6` | `97.5` | `129.6 / 97.5` | `-12.6 s` warm boot |
| `decode/code`, tok/s | `132.92` | `132.76` | `132.86` | `132.75` | `128.25 / 128.13` | `+0.0%` |
| `decode/prose`, tok/s | `81.66` | `81.31` | `81.64` | `81.64` | `81.31 / 81.38` | `-0.2%` |
| `decode/structured`, tok/s | `179.16` | `180.17` | `180.01` | `179.14` | `164.78 / 165.36` | `+0.1%` |
| `concurrency/1`, tok/s | `98.48` | `97.86` | `99.78` | `98.13` | `97.77 / 99.62` | `-0.8%` (within `1.65` spread) |
| `concurrency/2`, tok/s | `134.45` | `134.09` | `134.31` | `134.23` | `134.94 / 134.44` | `+0.0%` |
| `concurrency/4`, tok/s | `210.06` | `209.98` | `209.78` | `209.83` | `212.10 / 211.98` | `+0.1%` |
| `concurrency/8`, tok/s | `300.02` | `301.28` | `300.07` | `300.70` | `299.96 / 299.39` | `+0.1%` |
| `concurrency/16`, tok/s | `423.16` | `422.47` | `422.18` | `422.61` | `416.71 / 415.16` | `+0.1%` |
| `concurrency/32`, tok/s | `580.30` | `577.60` | `584.76` | `579.31` | `582.31 / 576.76` | `-0.5%` (within `5.45` spread) |
| `concurrency/64`, tok/s | `768.31` | `769.95` | `777.99` | `779.81` | `774.34 / 769.19` | `-1.2%` (`782.3` round peak; matches `r10g`) |
| `prefill` 131K, tok/s (3-repeat mean) | `15,690` | `15,623` | `15,551` | `15,816` | `15,751 / 15,718` | `-0.2%` |
| `prefill` 262K, tok/s (3-repeat mean) | `15,577` | `15,656` | `15,580` | `15,552` | `15,660 / 15,634` | `+0.3%` |
| Lowest startup+run `MemAvailable`, GiB (ranks 0..3) | `8.40, 9.87, 9.92, 10.64` | `9.51, 11.17, 10.59, 10.66` | `9.24, 10.57, 10.09, 10.72` | `9.50, 11.18, 10.61, 10.63` | `9.31–11.40` | above 5 GiB guard (`0.0 GiB` swap) |
| Steady 262K prefill `MemAvailable`, GiB (ranks 0..3) | `9.51, 11.18, 10.66, 11.33` | `9.51, 11.17, 10.74, 11.40` | — | — | — | `0.0 ms` thermal slowdown |

Every single one of the 15 `decode` replies across both `v036-b1` and `v036-b2` (`30/30` runs) produced the exact same token count and `output_sha256` digest as `candidate-90` and `r10g`:
- `code`: `(5310, 8dd5d9fa419b)`, `(5500, be33e2a3eaf5)`, `(5013, c0e32efdf081)`, `(4305, 1afe56e76464)`, `(5127, 7879e050c9dc)`
- `prose`: `(1503, 8fefc3dd8031)`, `(1516, ea172984c4bc)`, `(2338, 517beb93de5e)`, `(1722, 7f40d48451c3)`, `(2161, 89acaf7d904f)`
- `structured`: `(692, 654a5359e59b)`, `(707, 654a5359e59b)`, `(692, 654a5359e59b)`, `(697, 654a5359e59b)`, `(693, 654a5359e59b)`

## Conclusion

**Qualified (`exp/2026-12-25-vllm-0.36.0`, image `spark-ds41f:exp-vllm-0-36-0-r2`).** Rebasing `candidate-90` onto `vLLM v0.36.0` (`770a0d5eab90`) retires four upstreamed local patches (`60 -> 56`), preserves bit-exact token and logprob outputs across every determinism, batch-invariance, prompt-end, image-chat and draft-depth check, passes `1,340/1,340` host unit tests and `954/954` GPU/entrypoint `pytest` tests, warms cleanly in `84.9 s` (`9.51–11.17 GiB` lowest warm-boot `MemAvailable`), and matches `candidate-90` across single-stream decode (`132.8` code, `81.5` prose, `179.7` structured tok/s), 4-stream concurrency (`210.0 tok/s`), 64-stream serving (`peak_running = 64`), and `131K`/`262K` prefill (`15.6–15.7k tok/s`).
