# Fix `/v1/messages` Streaming `usage` 2x Double-Counting under `--enable-prompt-tokens-details`

Related issue: [#1330](https://github.com/christopherowen/spark-ds41f/issues/1330)

## 1. Why This Change Is Needed (Problem & Root Cause)

When `--enable-prompt-tokens-details` is active (enabled by default in `config/cluster.json`), streaming `/v1/messages` delegates to `OpenAIServingChat.chat_completion_stream_generator()` with `continuous_usage_stats=True`.

In `spark-ds41f-1126`, chunk #0 (`first_iteration`) and the terminal chunk emit **inconsistent** `usage` payloads:

1. **Chunk #0 (`first_iteration`)**: `vllm/entrypoints/openai/chat_completion/serving.py` builds `UsageInfo(prompt_tokens=num_prompt_tokens, completion_tokens=0, total_tokens=num_prompt_tokens)` **without** attaching `prompt_tokens_details`.
2. **`message_start` leaks unsplit `prompt_tokens`**: `AnthropicServingMessages` passes chunk #0's `usage` to `_build_anthropic_usage()`. Because `prompt_tokens_details` is `None`, `message_start` emits:
   ```json
   {"input_tokens": 1021, "cache_read_input_tokens": null, "cache_creation_input_tokens": null}
   ```
3. **Terminal chunk (`message_delta`) emits the true split**: On the final chunk, `prompt_tokens_details` is populated, so `message_delta` emits:
   ```json
   {"input_tokens": 0, "cache_read_input_tokens": 768, "cache_creation_input_tokens": 253, "output_tokens": 12}
   ```
4. **Exact 2x context double-count whenever `delta.input_tokens == 0`**: Whenever `cached_tokens + created_cache_tokens == prompt_tokens` (which occurs routinely when the uncached prompt tail aligns with the KV cache block size), clients that merge `message_start` and `message_delta` via `delta.input_tokens || start.input_tokens` (including **Claude Code**, where `0` is falsy in JavaScript) keep the stale full `prompt_tokens` (`1021`) from `message_start` **and** add `cache_read + cache_creation` (`768 + 253 = 1021`) from `message_delta`, reporting **exactly 2x** the true context length (`2042` instead of `1021`).

### Production Impact Observed Before the Fix
In long-horizon multi-turn coding sessions (Claude Code), crossing an `input_tokens == 0` turn near half the context budget immediately triggered premature forced auto-compaction:
- **Pre-fix (`deepseek7`)**: Turn 101 reached real `466K` tokens -> reported as **`932K`** -> forced auto-compaction -> post-compaction reasoning depth collapsed (`>=10K`-char thinking turns dropped from `23/100` before compaction to `0/293` after; mean thinking on visual-QA turns fell `7.1x` from `12,287` to `1,724` chars).

---

## 2. What the Modification Does

Patch: `vllm/0001-fix-anthropic-streaming-usage-prompt-tokens-details-double-count.patch` (`+14 / -1` lines across 2 files, verified `--fuzz=0` on `spark-ds41f-1126`):

1. **`vllm/entrypoints/openai/chat_completion/serving.py` (`+6` lines)**:
   - On chunk #0 (`first_iteration`), attach `prompt_tokens_details=_make_prompt_tokens_details(self.enable_prompt_tokens_details, num_cached_tokens, num_cache_creation_tokens, mm_token_counts)` — identical to the terminal chunk.
   - Result: `message_start` immediately carries the accurate split `(input_tokens, cache_read_input_tokens, cache_creation_input_tokens)` from the start of the stream, matching Anthropic's official streaming wire contract.
2. **`vllm/entrypoints/anthropic/serving.py` (`+8 / -1` lines)**:
   - Add a defensive guard in `message_start`: if `self.enable_prompt_tokens_details` is enabled and `origin_chunk.usage.prompt_tokens_details is None`, omit stale unsplit usage on `message_start` rather than leaking full `prompt_tokens` as `input_tokens`.

---

## 3. Measured Effects (4-Node TP4 DGX Spark Cluster)

### 3.1 Live Wire Verification Matrix
Script: `tests/verify_usage.py`, raw receipt: `runs/verify-usage-2026-11-29.txt`.

| Test Case | `prompt_tokens` (`mod 256`) | `message_start` `(in, cr, cc)` | `message_delta` `(in, cr, cc, out)` | Merged Context (`in+cr+cc`) | Status |
| --- | ---: | --- | --- | ---: | :---: |
| Cold prompt | `586` (`74`) | `(74, 0, 512)` | `(74, 0, 512, 12)` | **`586`** (`1.00x`) | PASS |
| Warm (`in > 0`) | `625` (`113`) | `(113, 256, 256)` | `(113, 256, 256, 12)` | **`625`** (`1.00x`) | PASS |
| Boundary sweep `249..252` | `1017..1020` | `(505..252, 512..768, 0)` | `(505..252, 512..768, 0, 12)` | **`1017..1020`** (`1.00x`) | PASS |
| **Exact former 2x trigger** | **`1021` (`253`)** | **`(0, 768, 253)`** | **`(0, 768, 253, 12)`** | **`1021` (`1.00x`, was `2042`)** | **PASS** |
| Non-streaming `/v1/messages` | `1021` (`253`) | — | `(0, 768, 253, 12)` | **`1021`** (`1.00x`) | PASS |
| OpenAI `/v1/chat/completions` (`continuous_usage_stats=True`) | `625` | `cached=256, created=256` | `cached=256, created=256` | Consistent across chunks | PASS |

### 3.2 Long-Horizon Multi-Turn Production Soak (Claude Code)

| Session | Total Turns | Peak Real Context | `in=0` Boundary Turns Crossed | 2x Double-Count Events | Forced Auto-Compacts |
| --- | ---: | ---: | --- | ---: | ---: |
| Pre-fix (`deepseek7`) | 440 | `466K` (reported **`932K`**) | Hit at Turn 101 | **Yes (`2.00x`)** | **Forced at Turn 101** |
| **Post-fix (`deepseek8`)** | **172** | **`600K`** | **2 turns** (incl. Turn 103 at `450K`: `in=0, cr=449,280, cc=1,024`) | **`0`** | **`0`** |

---

## 4. Side Effects, Trade-offs & Limitations

- **Model arithmetic, sampling, and greedy determinism**: **Zero impact** — pure API-layer usage metadata fix; touches no tokenizers, kernels, KV cache logic, or CUDA graphs.
- **Latency and throughput**: **Zero overhead** — `_make_prompt_tokens_details` reads already-computed integer counters from the engine output once per request.
- **OpenAI `/v1/chat/completions`**:
  - When `stream_options.continuous_usage_stats=True` and `--enable-prompt-tokens-details` are both active, chunk #0 now populates `prompt_tokens_details` instead of `null` (consistent with the terminal chunk).
  - Standard OpenAI streaming (without `continuous_usage_stats`) and non-streaming requests are **100% unchanged**.
- **Deployments without `--enable-prompt-tokens-details`**:
  - `_make_prompt_tokens_details(...)` returns `None` and the Anthropic `message_start` guard is gated on `if self.enable_prompt_tokens_details`, so behavior when the flag is disabled is **100% unchanged**.
- **Defensive guard fallback**:
  - If an unknown upstream path ever leaves `prompt_tokens_details=None` on chunk #0 while `--enable-prompt-tokens-details` is on, `message_start` emits `usage=None` instead of unsplit `prompt_tokens`, deferring usage reporting to `message_delta`. Under normal execution, fix #1 always populates `prompt_tokens_details` on chunk #0, so `message_start` always carries valid split usage.

---

## 5. How to Apply & Reproduce

1. Apply `vllm/0001-fix-anthropic-streaming-usage-prompt-tokens-details-double-count.patch` cleanly (`patch -p1 --fuzz=0`) on `spark-ds41f-1126`.
2. Against a live vLLM endpoint running with `--enable-prompt-tokens-details`, run:
   ```bash
   VLLM_BASE_URL=http://127.0.0.1:8000 python3 tests/verify_usage.py
   ```
   Confirm `BOUNDARY_PROBE_4` reports `start=(in=0, cr=768, cc=253, out=0)`, `delta=(in=0, cr=768, cc=253, out=12)`, and `claude_code_merged=1021 (exact 1x)`.

## 6. Quality and Safety Gates

- Model arithmetic, sampling, and greedy determinism: **100% bit-identical** to `spark-ds41f-1126`.
- Live 4-node soak: `0` errors across 4 nodes, `14–16 GiB` `MemAvailable` per node across >6 hours of multi-tenant load (`Running = 4–13 reqs`), `0` double-count events across `172` turns / `600K` context.
