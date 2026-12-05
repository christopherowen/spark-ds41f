# Configurable CED Replay Window (`VLLM_DS41_CED_REPLAY_WINDOW`, default `128`)

Related issue: [#1330](https://github.com/christopherowen/spark-ds41f/issues/1330)

## 1. Why This Change Is Needed (Problem & Root Cause)

DeepSeek-V4.1 splits its 40 transformer layers into two stages:
- **Encoder (layers `0..19`)**: runs on all prompt tokens.
- **Decoder (layers `20..39` — 20 layers)**: each layer applies causal sliding-window attention (SWA) with a `128`-token window.

Because 20 causal SWA-128 layers are stacked sequentially, the causal receptive field of the final prompt token (which produces the first generated token `t=0`) extends back **`20 * 128 = 2,560` tokens** (`[L - 2560, L)`).

### How Official `DeepInfer` Handles This
In official [DeepInfer](https://github.com/deepseek-ai/DeepInfer), YoCo/CED decoder prefill truncation is **explicitly configurable rather than hardcoded**:
- `deepinfer/environ.py`: `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` defaults to **`"off"`** (`off | mask | compact`) paired with configurable `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`.
- `eval/run_eval.py` (official AIME / GPQA / HLE evaluation harness): leaves truncation **`"off"`** (full untruncated decoder prefill) during benchmark evaluations, whereas `examples/benchmark.py` / `README.md` treat `compact` + `KEEP_TOKENS=140` as an explicit throughput-oriented opt-in knob.
- `doc/inference_deployment_qa.md`: explicitly notes that bounded `128`-token replay *"yields an approximate SWA KV cache"*, whereas *"reconstructing it exactly would require running the last 2,560 tokens through 20 decoder layers"*.

In `spark-ds41f-1126`, Chunked Encoder-Decoder compaction (CED) hardcodes `CED_WINDOW = 128` unconditionally for all normal requests, giving operators no opt-in knob for exact SWA reconstruction (even for quality-first serving or evaluations):
1. **Truncated receptive field on cold/cache-miss prefills**: For any prompt longer than `128` tokens (without `prompt_logprobs`), CED discards rows `[0, L - 128)` before entering decoder layer `20`. Layers `21..39` therefore cannot attend to valid layer `20..38` decoder hidden states across `[L - 2560, L - 128)`.
2. **Measurable `t=0` logit shift vs Official `api.deepseek.com` and premature CoT truncation**: On cold `625t` tool-calling coding prompts (`P1_lux_625`), truncating at `128` rows inflates premature `p("</think>")` at `t=0` to `0.02022` (**+48.2%** above Official API's 3x mean `0.01364` / range `[0.01206, 0.01627]`, and **+40.8%** above local full prefill `0.01436`), truncating greedy Turn-1 reasoning (`527t / 1,327 chars -> 298t / 609 chars`) and lowering live `T=1.0` deep-thinking (`>=15K` chars) rate from Official's `91.7%` (`11/12`) down to `37.5%` (`15/40`, Fisher `p = 0.00204`). On a `125t <= 128` negative control (`P3_lux_notools_125`), `CED=128` and `FULL` are identical (`KL = 0.000000`), confirming the shift originates specifically from `> 128`-token CED truncation.
3. **Coupling blocked tuning**: `ced.py` and `nvidia/model_state.py` reused `CED_WINDOW` for both **how many prompt rows enter the decoder** and **`max_cudagraph_query_len` / CUDA graph warmup / short-query compaction checks**. Operators could not raise the decoder replay window to `2560` without inflating or breaking CUDA graph capture.

---

## 2. What the Modification Does

Patch: `vllm/0001-feat-dsv41-configurable-ced-replay-window.patch` (`+29 / -6` lines across 2 files).

It cleanly decouples the **CUDA graph boundary** from the **decoder replay window**:

- **`CED_CUDAGRAPH_QUERY_LEN = 128`** *(fixed constant)*:
  - Continues to control `max_cudagraph_query_len`, CED warmup tensor sizing (`CED_CUDAGRAPH_QUERY_LEN + 1`), and `compacts_short_queries`.
  - Result: FULL CUDA graph capture shapes, memory pool, and decode-path graph dispatch remain **100% unchanged**.
- **`CED_WINDOW = max(128, int(os.environ.get("VLLM_DS41_CED_REPLAY_WINDOW", "128")))`** *(opt-in env var, default `128`)*:
  - Controls how many trailing prompt rows are retained through decoder layers `20..39` during cold/cache-miss prefill compaction.
  - Registers compaction staging buffer capacities up to `min(max_num_tokens, max_num_reqs * CED_WINDOW)` in `nvidia/model_state.py`.
  - Logs `CED replay window=<N>, max_cudagraph_query_len=128` once at startup for observability.

### Scope Boundaries
- **Default (`VLLM_DS41_CED_REPLAY_WINDOW` unset or `128`)**: No behavior change — bit-identical to `spark-ds41f-1126`.
- **Opt-in (`VLLM_DS41_CED_REPLAY_WINDOW=2560`)**: Replays the full `20 * 128 = 2,560`-token causal SWA cone on cold/cache-miss prefills while keeping decode CUDA graphs capped at `128`. On long prompts (e.g., `100K` tokens), CED still skips `97.4%` of decoder prefill rows while remaining mathematically lossless for 20-layer SWA-128.
- **APC prefix-cache hits (`attention.py` `prefill_replay_window = 128`)**: Intentionally **left unchanged** (Section 3.3 proves cache-hit divergence is within cold-run noise, whereas raising it would waste 7x–10x prefill compute on cache hits).

---

## 3. Measured Effects (4-Node TP4 Ring on GB10 vs Official `api.deepseek.com`)

### 3.1 Cold / Cache-Miss `t=0` Logprob Parity vs Official DeepSeek API & Local Full Prefill
Receipts: `runs/ced-128-vs-full-and-official-2026-11-28.json`, `runs/ced-2560-parity-2026-11-29.txt`, `runs/ced-3500t-compaction-2026-11-29.txt`.

| Probe | Mode | `t=0` Top Probabilities | Greedy Turn-1 Output / Status |
| --- | --- | --- | --- |
| `P1_lux_625` (`625t`, cold) | **Official `api.deepseek.com` (3x mean)** | `The: 0.9387, We: 0.0461, </think>: 0.01364` (`[0.01206, 0.01627]`) | Reference baseline |
| `P1_lux_625` (`625t`, cold) | Old `CED_WINDOW=128` | `The: 0.89647, We: 0.08205, </think>: 0.02022` (**+48.2% vs Official**, outside range) | `298t / 609 think chars` (truncated early) |
| `P1_lux_625` (`625t`, cold) | Local `FULL` (`prompt_logprobs=0`) | `The: 0.91101, We: 0.07356, </think>: 0.01436, Let: 0.00043` | `527t / 1,327 think chars` |
| **`P1_lux_625` (`625t`, cold)** | **Patched `CED_WINDOW=2560`** | **`The: 0.91101, We: 0.07356, </think>: 0.01436, Let: 0.00043` (5-decimal exact vs `FULL`; inside Official band)** | **`695t / 1,909 think chars`** |
| `P2_jn_626` (`626t`, cold) | **Official `api.deepseek.com` (3x mean)** | `</think>: 0.04095` (`[0.03824, 0.04369]`) | Reference baseline |
| `P2_jn_626` (`626t`, cold) | Old `CED_WINDOW=128` | `The: 0.87907, We: 0.07515, </think>: 0.04314` (top edge of Official band) | `131t / 188 think chars` (truncated early) |
| `P2_jn_626` (`626t`, cold) | Local `FULL` (`prompt_logprobs=0`) | `The: 0.89743, We: 0.06057, </think>: 0.03920, Let: 0.00182` (inside Official band) | `311t / 485 think chars` |
| **`P2_jn_626` (`626t`, `256t` warm prefix)\*** | **Patched `CED_WINDOW=2560`** | **`The: 0.89765, We: 0.06688, </think>: 0.03281, Let: 0.00150`** | **`1,024t / 4,434 think chars`** |
| `P3_lux_notools_125` (`125t <= 128`, control) | Old `CED_WINDOW=128` vs `FULL` | `</think>: 0.00040` vs `0.00040` (`KL = 0.000000`) | Confirms shift only occurs at `L > 128` |
| **`3,500t` Compaction Probe** *(drops `[0, 940)`, replays `[940, 3500)`)* | **Patched `CED_WINDOW=2560` vs `FULL`** | `{' exact': 0.99987, '<eos>': 3e-5, '\n\n': 3e-5, ' ex': 2e-5, 'ex': 2e-5}` vs **identical** | **5/5 top-5 exact match to 5 decimals** |
| **`17,900t` Chunk-Straddling + Warm APC** | Cold (`2.64s`) + Warm `+7t` (`0.35s`) | Cold `p(' the') = 0.99993`; Warm `cached_tokens = 17,664` | **PASS** (clean chunk boundary + APC hit) |

*\*Note: In `runs/ced-3500t-compaction-2026-11-29.txt`, `P2_jn_626` reused `256` cached prefix tokens from `P1_lux_625` on the default run while `prompt_logprobs=0` bypassed prefix caching (`cached_tokens=0`). On both fully cold probes (`P1_lux_625` and `3,500t` active compaction), `CED_WINDOW=2560` matched `FULL` to all 5 reported decimal places.*

### 3.2 Live Sampling Turn-1 Reasoning Depth vs Official `api.deepseek.com` (`T=1.0, top_p=1.0, max_tokens=12288`)
Receipt: `runs/ced-128-vs-full-and-official-2026-11-28.json`. For `625t`/`626t` prompts (`L <= 2,560`), `CED_WINDOW=2560` and `FULL` (`prompt_logprobs=0`) execute the exact same untruncated 20-layer decoder prefill (confirmed to 5 decimal places above):

| Prompt (`effort=max`, tool-calling) | Group | `N` | Deep Thinking (`>= 15K` chars) | Early Cutoff (`< 1.5K` chars) | Mean `thinking_chars` |
| --- | --- | ---: | :---: | :---: | ---: |
| `P2_jn_626` (`626t`) | **Official `api.deepseek.com` (`/beta`)** | 3 | `2/3 (66.7%)` | `1/3` | `28,174` |
| `P2_jn_626` (`626t`) | Spark `CED_WINDOW=128` (old default) | 6 | **`0/6 (0.0%)`** | `4/6` | **`1,035`** |
| **`P2_jn_626` (`626t`)** | **Spark Untruncated (`FULL`, equiv. `CED=2560`)** | 4 | **`2/4 (50.0%)`** | `2/4` | **`20,848` (`20.1x` recovery)** |
| `P1_lux_625` (`625t`) | **Official `api.deepseek.com` (all)** | 9 | `9/9 (100.0%)` | `0/9` | `35,297` |
| `P1_lux_625` (`625t`) | Spark `CED_WINDOW=128` (all / `/v1/messages`) | 34 / 23 | `15/34 (44.1%)` / `5/23 (21.7%)` | `11/34` / `10/23` | `15,489` / `10,857` |
| **`P1_lux_625` (`625t`)** | **Spark Untruncated (`FULL`, equiv. `CED=2560`)** | 4 | **`3/4 (75.0%)`** | **`0/4 (0.0%)`** | **`20,655`** |
| **Pooled (`625t + 626t`)** | Official (`12`) vs Old `CED_WINDOW=128` (`40`) | 12 vs 40 | `91.7%` vs `37.5%` | `8.3%` vs `37.5%` | `33,516` vs `13,321` (Fisher **`p = 0.00204`**, MW **`p = 0.00117`**) |
| **Pooled (`625t + 626t`)** | **Official (`12`) vs Untruncated (`8`)** | 12 vs 8 | **`91.7%` vs `62.5%`** | `8.3%` vs `25.0%` | **`33,516` vs `20,752`** (Fisher **`p = 0.255`**, MW **`p = 0.157`** — gap no longer significant) |

### 3.3 Why APC Cache Hits (`prefill_replay_window = 128`) Should Stay `128`
Receipt: `runs/apc-9fork-kl-2026-11-29.txt`, probe script: `probes/run_apc_fork_probe.py`.

We probed 9 real Phase-1 high-entropy architectural decision forks extracted from actual multi-turn coding sessions with strict `0-token` length verification (`pt_warm == pt_cold1 == pt_cold2`, 2x warm + 2x cold controls):

| Subset | `KL_wself` (warm repeat) | `KL_cself` (cold salt baseline) | **`KL_apc` (`warm 128` vs `cold 2560`)** |
| --- | ---: | ---: | ---: |
| All real forks (`N=9`) | `0.00090` | **`0.05817`** | **`0.04995`** (`< KL_cself`) |
| Narrow APC replay (`unc_w < 400`, `N=8`) | `0.00000` | **`0.06346`** | **`0.05502`** (`< KL_cself`) |

Even on the highest-entropy fork (`API2_T03_fork_RoomEnv`, `unc_w=176`), `WARM(128)` gave `p(" Room") = 0.2078` vs `COLD(2560)` `0.1565` (no suppression). Raising `prefill_replay_window` to `2560` on APC hits would waste 7x–10x prefill compute on cache hits and disable caching for `L <= 2,815` with no measurable quality gain.

### 3.4 Live Multi-Tenant Pure-Decode Throughput (`VLLM_DS41_CED_REPLAY_WINDOW=2560`)
Measured across a 5.5-hour live multi-user soak (`2,005` vLLM engine metric samples) on a 4-node TP4 ring:

| Concurrency (`Running`) | Pure Decode (`prompt < 50 tok/s`) Aggregate | Per-Request Pure Decode | Reference `1120` `tp4-ring` (`temp=1.0`) |
| ---: | ---: | ---: | ---: |
| `R=2` | `125.3 tok/s` | `62.6 tok/s` | — |
| `R=4` | `164.2 tok/s` | `41.1 tok/s` | — |
| `R=8` | **`211.2 tok/s`** (peak `264.8`) | `26.4 tok/s` | **`210.0 tok/s`** (**100.6% parity — 0% regression**) |
| `R=10–11` | **`232.2–240.3 tok/s`** (peak `291.0` at `R=7`) | `21.8–23.2 tok/s` | `c8 (210)` – `c16 (276.6)` curve |

---

## 4. Side Effects, Trade-offs & Limitations

### When Default (`VLLM_DS41_CED_REPLAY_WINDOW` unset or `128`)
- **Zero side effects**: bit-identical arithmetic, identical CUDA graphs, identical memory usage, and identical throughput; passes upstream determinism gates unchanged.

### When Opted In (`VLLM_DS41_CED_REPLAY_WINDOW=2560`)
1. **Pure decode throughput / latency: No regression (`0%`)**.
   - Because `max_cudagraph_query_len` remains `128`, decode steps dispatch the exact same FULL CUDA graphs (`R=8` pure decode `211.2 tok/s` vs `210.0 tok/s` reference).
2. **Cold / cache-miss prefill cost (`uncached_tokens > 128`): Deliberate accuracy-vs-compute trade-off**.
   - Whenever a prefill chunk has `> 128` uncached tokens, up to `2,560` trailing rows (instead of `128`, up to 20x more rows) run eager through the 20 decoder layers (`layers 20..39`).
   - **High-hit-rate multi-turn serving (`98.8%` prefix cache hit rate, `R=6..9` live soak)**:
     - `prompt < 128 tok/s` (`36.6%` of windows): `191–195 tok/s` (no impact)
     - `128 <= prompt < 500 tok/s` (`41.0%` of windows): `187.3 tok/s` (`-3.5%`)
     - `500 <= prompt < 2,000 tok/s` (`15.6%` of windows): `165.5 tok/s` (`-15%`)
     - `prompt >= 2,000 tok/s` (`6.8%` of windows): `115.5 tok/s` (`-40%` during heavy cold-prefill bursts)
     - Overall mixed afternoon aggregate: **`177–198 tok/s`** (matching `1120` Poisson `0.7 req/s` baseline `180.3 tok/s`), i.e., **~2%–5% net aggregate overhead** under realistic agentic caching.
   - **0%-cache-hit cold prefills (`4K–32K` tokens)**: TTFT rises modestly for the extra `<= 2,432` decoder rows (typically a few hundred milliseconds on 4-node TP4 ring; amortized to `<2%` on `131K–1M` long-context prefills because encoder layers `0..19` already process all tokens).
3. **Memory footprint**:
   - CUDA graph pool size is **unchanged** (full `192`-row graph capture intact).
   - Compaction staging buffer capacities register additional sizes up to `min(max_num_tokens, max_num_reqs * CED_WINDOW)`. On 4-node TP4, host `MemAvailable` held steady at **`14–16 GiB`** throughout the 5.5h soak (negligible delta). Tighter-memory deployments (e.g., TP3 near startup memory guard limits) should re-check startup headroom before enabling `2560`.
4. **Harmless startup warning**:
   - Because `VLLM_DS41_CED_REPLAY_WINDOW` is read directly in `ced.py` (not yet registered in `vllm/envs.py`), vLLM emits one benign startup log line: `WARNING: Unknown vLLM environment variable detected: VLLM_DS41_CED_REPLAY_WINDOW`. Registering the variable in `vllm/envs.py` on promotion eliminates this warning.
5. **Logit determinism vs `CED_WINDOW=128`**:
   - Setting `2560` **intentionally changes** `t=0` logits on cold prompts `> 128` tokens so they match full prefill rather than the truncated 128-row approximation. Keeping `128` as the default ensures existing `spark-ds41f` determinism gates remain bit-exact unless operators explicitly opt in.

---

## 5. How to Enable & Reproduce

1. Apply `vllm/0001-feat-dsv41-configurable-ced-replay-window.patch` cleanly (`patch -p1 --fuzz=0`) on `spark-ds41f-1126`.
2. Start vLLM with the opt-in environment variable on all ranks:
   ```bash
   export VLLM_DS41_CED_REPLAY_WINDOW=2560
   ```
   Verify startup logs report:
   ```text
   CED replay window=2560, max_cudagraph_query_len=128
   ```
3. Reproduce `P1_lux_625`, `P2_jn_626`, `P3_lux_notools_125`, the `3,500t` active compaction parity check, the `17,900t` chunk-straddling + warm APC check, and greedy Turn-1 depth inside the container:
   ```bash
   python3 probes/run_ced_parity_probe.py --base-url http://127.0.0.1:8000
   ```
   *(All exact prompt strings, system prompt, and tool schemas used in Sections 3.1–3.2 are embedded verbatim in `probes/run_ced_parity_probe.py`.)*
4. To revert to `1126` bit-identical behavior at any time, unset `VLLM_DS41_CED_REPLAY_WINDOW` (or set it to `128`) and restart.

## 6. Quality and Safety Gates

- **Default (`unset` / `128`)**: 100% bit-identical to `spark-ds41f-1126`; passes upstream determinism gate unchanged.
- **Opt-in (`2560`)**: `0` request errors across 4 nodes over 5.5h live soak, `14–16 GiB` `MemAvailable`, full `192`-row CUDA graph capture intact, exact 5-decimal `t=0` parity vs full prefill at `625t` (landing inside Official `api.deepseek.com`'s `[0.01206, 0.01627]` band) and `3,500t`, and `0%` pure-decode throughput regression (`R=8` `211.2 tok/s`).
