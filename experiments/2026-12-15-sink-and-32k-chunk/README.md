# 2026-12-15: 1214 BOS-sink threshold survey (#1420) and `tp4-ring` 32K chunk TTFT/stall A/B (#1423)

- **Base commit:** `f8b69bc4abf` (`origin/candidate-84`, image `spark-ds41f:candidate-84-r3`, 31 vLLM patches incl. `#1425` and `#1421`, `tp4-switched` `moe_slice_tokens: 4096`)
- **Hardware:** 4× DGX Spark (GB10, `7.0.0-1019-nvidia-64k`, `tp4-ring`, `kv_cache_memory_bytes: 17716740096` / `16.50 GiB`, `max_num_seqs: 32`)
- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f477ea07125394e8be834696f6f9b13cfe`)

---

## 1. Issue #1420 — 1214 BOS-sink `|residual[2455]|` survey and threshold check

### 1a. Live reproduction on `spark-ds41f:1214` (`threshold = 85,000`)

Direct `/v1/chat/completions` probes against production `spark-ds41f:1214`:
- `messages=[{"role": "user", "content": "Hello"}]`, `thinking=False`, `T=0.0`: **collapsed** (`"Hello! How's your day going? Is there\n there anything I can help you with?"`)
- `messages=[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"}]`, `thinking=False`, `T=0.0`: **collapsed** (`"Hello! How may I\nI assist you today?"`)
- `messages=[{"role": "user", "content": "ok"}]`, `thinking=False`, `T=0.0`: **collapsed** (`"Great! What would you\n you like to do next?"`)
- `Hello` (`thinking=False`, `T=1.0`, `n=10`): **5/10 collapsed** (`Is thereasomething`, `Is there \nthere`, `Is there\n there`, `can脂 help`, `Is thereK there`)
- `sys + Hello` (`thinking=False`, `T=1.0`, `n=10`): **10/10 collapsed** (incl. `I模块化`, `I诗文`, `I |I`, `I\nI`, and a leaked internal `<ds_safety>[用户未成年]否...` safety template)
- `Hello` (`thinking=True`, `T=1.0`, `n=10`): **3/10 collapsed** (`What can I#`, `What can Iestimate`, `How can4 I help`)
- Metric delta during those 35 probes: `vllm:sink_flagged_rows_total{row="draft_zero"} = +46`, `{row="drafter"} = +35` (primary `' can'` sinks at 88k–98k were rejected, then secondary sinks slipped under `85,000`).

### 1b. Detector-only 202,843-token survey (`tp4-sink-survey.json`, `threshold = 20,000`, `rejection = false`)

380 prompts (`256` Sonar default prompts, `32` thinking prompts, `20` number-dense CSV/SQL/hex/table/JSON/Prometheus prompts, and `72` short collapse probes) at concurrency 16 (`687.3 s`, `202,843` generated tokens, `466` events >= `20,000`):

| Group | Requests | Generated tokens | Events >= 20k | Max `|residual[2455]|` | Top context |
|---|---:|---:|---:|---:|---|
| `ordinary_default` | 256 | 157,578 | 243 | **64,256** | `d106`: `recommended for Days[ ]6–7` (next `59,392` `d062` `NUMERIC[(]6, 2)`) |
| `number_dense` | 20 | 19,593 | 122 | **60,672** | `num19`: `.1, -6.8,[ -]4.5]` (next `59,648` `num06`) |
| `ordinary_think` | 32 | 23,994 | 57 | **54,016** | `d022_think`: `[202]3-2024` |
| **All ordinary combined** | **308** | **201,165** | **422** | **64,256** | **0 rows >= 65,000** (virtually identical to `1017`'s `62,720` ceiling over 358K tokens) |
| `collapse_probe` | 72 | 1,678 | 44 | **98,304** | First-sink collapses spanned **68,096–98,304** (`68,096` on `ok -> Great! What would[ you]`, `78,336` `Thanks!`, `82,944`–`84,992` `Hello`/`ok`, `91,136`–`98,304` primary sinks) |

### 1c. Live rejection check at `threshold = 70,000` (`tp4-sink-70k.json`, `rejection = true`)

Re-ran all 72 collapse probes plus targeted `/v1/completions` prompt-row probes:
- **Fixed:** `hello_nosys_t0` clean (`"Hello! How's your day going? Is this your first time using Deepseek?"`), `hello_think_t1` **0/10** collapses (was 3/10), `hello_nosys_t1` **1/10** collapse (was 5/10), `ok_nosys_t0` clean (`"Great! How can I help you today?"`).
- **Still leaked under `70,000` (key finding beyond #1420):**
  - `sys + "Hello" -> "Hello! How may I"` (`top_logprobs = [('\n', -2.69), ('<', -3.59), ('#', -3.60), (' ', -4.02), ('\n\n', -4.07)]`): **0 Sink log lines at `70,000`** even as a direct prompt-row probe — collapsed on `p_hello_sys_t0` (`\nI`) and 3/10 `p_hello_sys_t1` (`I模块化`, `Isha`, `I\n\nI`).
  - `"Hello" -> "Hello! How's your day going? Anything I can"` (`top_logprobs = [('\n', -2.59), ('<', -3.23), ('#', -3.48)]`): **0 Sink log lines at `70,000`**.
  - `"ok" -> "Great! What would you"` (`top_logprobs = [('\n', -2.62), ('<', -3.27), ('#', -3.57)]`): measured **`68,096`** in Arm A; leaked on 2/10 `p_ok_nosys_t1`.

**Conclusion (#1420):**
- On `1214`, the ordinary-text tail did **not** move down (`64,256` max across 201,165 tokens vs `62,720` across 358,785 on `1017`), while the BOS-sink band dropped from `116.7k–118.8k` (`1017`) to `~65k–98.3k` (`1214`).
- Lowering `threshold` from `85,000` to `70,000` is a clean immediate mitigation (`0` false positives in 201K tokens, ~1 FP per 1M tokens) that eliminates ~85% of greeting collapses, **but a single raw `|residual[2455]|` threshold cannot eliminate all secondary `1214` sinks without colliding with ordinary number tokens (`64,256`)**.
- Clean structural follow-up if full 0-leak elimination is wanted: keep unconditional rejection at `>= 85,000` (or `>= 70,000`), and in the `50,000–85,000` band gate on the unmistakable BOS-sink distribution signature (e.g. top-1 token `\n` with flat max-prob / high entropy, where clean high-`|2455|` number tokens have top-1 digit logprob `-0.01` to `-0.55` vs `-2.3` to `-2.7` on BOS sinks).

---

## 2. Issue #1423 — `tp4-ring` `max_num_batched_tokens: 32768` vs `16384` TTFT & stall A/B

Measured on `tp4-ring` (`spark-ds41f:candidate-84-r3`, identical `sp_prefill.moe_slice_tokens: 32768`, `kv_cache_memory_bytes: 16.50 GiB`, `--prefill-yield short --prefill-yield-limit-s 10`). Two independent `16384` boots verified A/A repeatability before the verified `32768 / 32576` run:

| Metric | `chunk=16384` (boot 1) | `chunk=16384` (boot 2 A/A) | `chunk=32768` (`lpt=32576`) | Delta (`32K` vs `16K`) |
|---|---:|---:|---:|---:|
| Solo short TTFT (`sonar_ttft`, 7 / 30 / 68 tok) | `44.7 / 71.0 / 97.5 ms` | `46.2 / 71.7 / 98.0 ms` | `45.0 / 71.6 / 96.9 ms` | ~0% (flat) |
| Mixed traffic (`sonar_mixed`, 6K prompts) short TTFT med / max | `189.1 / 203.9 ms` | `195.3 / 210.9 ms` | `194.9 / 214.6 ms` | ~0% (6K fits in 16K) |
| **Concurrent short-probe TTFT during 131K prefill** (`sonar stall`, 500-tok probes @ 2,5,8,11,14s) — **p50** | **`0.93 s`** (`0.83–1.04 s`) | **`0.98 s`** (`0.92–1.03 s`) | **`1.89 s`** (`1.44–2.33 s`) | **`+0.93 s` (+97%, ~2.0× worse)** |
| **Concurrent short-probe TTFT during 131K prefill** — **max (peak)** | **`1.68 s`** (peak `1.75 s`) | **`1.74 s`** (peak `1.76 s`) | **`2.34 s`** (**peak `2.95 s`**) | **`+0.63 s` (peak `+1.19 s`, breaches 2.0 s SLO)** |
| **Active decode stream stall during 131K prefill** (`3 streams`) — **worst (peak)** | **`1.48 s`** (`1.49 s`) | **`1.51 s`** (`1.55 s`) | **`2.87 s`** (**`2.94 s`**) | **`+1.37 s` (+92%, ~2× longer freeze)** |
| **Active decode stream stall** — **during-prefill mean gap** | `0.54 s` | `0.52 s` | **`0.89 s`** | **`+0.36 s` (+68%)** |
| 131K prefill rate under 3 decode streams (`stall` tps) | `8,847 tok/s` | `8,827 tok/s` | **`9,632 tok/s`** | **+8.9%** |
| Solo cold prefill (`16K / 32K / 64K / 131K`) | `10,102 / 10,821 / 10,718 / 10,842` | `10,042 / 10,845 / 11,012 / 10,788` | **`10,668 / 11,326 / 11,432 / 11,572`** | **+5.6% / +4.5% / +5.2% / +7.0%** (`12.1 s -> 11.3 s` at 131K) |
| **`MemAvailable` (`dgx1 / dgx2 / dgx3 / dgx4`)** | **`15.58 / 17.53 / 17.55 / 17.32 GiB`** | **`15.56 / 17.49 / 17.55 / 17.26 GiB`** | **`9.88 / 11.80 / 11.87 / 11.67 GiB`** | **`-5.7 GiB` per rank** (`dgx1 < 10 GiB`) |

**Conclusion (#1423):**
- Keep `tp4-ring` default at **`max_num_batched_tokens: 16384`** (`--long-prefill-token-threshold 16192`).
- Raising to `32768` gives `+5%` to `+7%` solo prefill throughput (`-0.8 s` on a 131K solo prompt), but **doubles concurrent short-request TTFT** (`0.95 s -> 1.89 s` p50, peak `2.95 s`, breaching the `2.0 s` release SLO), **doubles active decode stream stalls** (`1.50 s -> 2.87 s`, peak `2.94 s`), and costs **`-5.7 GiB` per rank** on `tp4-ring` (pushing `dgx1` to `9.88 GiB` free because `sp_prefill.moe_slice_tokens: 32768` sizes the SP MoE workspace to the full 32K chunk).
- Users running single-stream batch/agent workloads who want the `+7%` prefill lift can opt in via `config/site.json` (`serve_options`), while interactive multi-stream `tp4-ring` should stay at `16384`.
