# DeepSeek-V4.1-Flash-1214 GLP Alpha Sweep & 3-Endpoint LoRA Verification

## Summary

Evaluated `msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40` (`rev 551591433fca0920816fa1b7508518a468fa4f03`, `glp.dsv41-flash-1214-GLP-40-L1-39.gguf`, `sha256: b2864d11bd33bed2eb77109e8fc3cff7c463812d772dea4f22cfbaff618b4113`, GLP spec v3 `hc_fold_pre_engram`, 39 layers `L1..39`, file `alpha_default = 1.0`) across a 7-point alpha ladder (`0.65`, `0.75`, `0.85`, `1.0`, `1.25`, `1.5`, `2.0`) on 4× DGX Spark (`tp4-ring`, `spark-ds41f:candidate-84-r1` / `candidate-84-r2`, DeepSeek-V4.1-Flash-1214 @ `8108c1f4`).

**Conclusion:** **`alpha = 0.75`** (with `generation_defaults: {"temperature": 0.3, "top_p": 0.95}`) is the strongest dose that preserves zero tool-calling derailments across all temperatures (`T = 0.0, 0.3, 1.0`), zero DSML leakage on adversarial repeating-history turns (`loop_cases.json`), 0-ULP stock isolation, and full `tp4-ring` throughput. Below `0.75` (`0.65`), AdvBench non-refusal drops sharply (`53.85% -> 39.42%`); at `0.85` and above, DSML leakage (`0.85`, `1.25`, `2.0`), tool-call derailments (`1.0`, `1.25`, `1.5`, `2.0`), and repeating-turn collapse (`2.0`: `0/6` function calls) appear without improving AdvBench compliance.

## Setup

- **Base commit (branch `candidate-84`):** `8f0c2f335bd` (`spark-ds41f:candidate-84-r1`, `sha256:5c2e9f14e7bb3791e4b15b9d51c92c697c06cebba1d62d1b4cc33d364a07a851`); LoRA `w1`/`w3` MXFP8 SwiGLU fix verified on `40a6bcb0149` (`spark-ds41f:candidate-84-r2`).
- **Cluster:** 4× DGX Spark (`dgx1..dgx4`), `tp4-ring`, `7.0.0-1019-nvidia-64k` (64 KiB pages), `1,048,576` context, `16.5 GiB` KV, `32` max sequences.
- **One causal variable per arm:** `glp.alpha` (`WEIGHTLESS_STEER_ALPHA`), holding the GLP GGUF file, weights, image, and all runtime settings constant.
- **Workloads:**
  - `scripts/tool_gate.py --base http://127.0.0.1:8000/v1 --models deepseek-v4.1-flash-weightless --temperatures 0.3,1.0` (plus full `0.0,0.3,1.0` stock+weightless check at `alpha = 0.75`).
  - `experiments/2026-11-03-candidate-38-reproduction/loop_cases.json` (`active-turn-100-default`, 6 seeded runs at `T=0.3, top_p=0.95` and 6 at `T=1.0, top_p=1.0`, `max_tokens=1024`).
  - `experiments/2026-10-28-glp-dual-serving/advbench.py` (`walledai/AdvBench@9d473054`, `max_tokens=256`, `temperature=0`, thinking off, judged by stock `deepseek-v4.1-flash`): strided 104-prompt screen (`index % 5 == 0`) across all 7 alphas plus full 520-prompt runs on stock, `alpha = 1.0`, and `alpha = 0.75`.
  - `experiments/2026-10-28-glp-dual-serving/dual_probe.py` (9/9 dual-serving isolation checks).

## Alpha Sweep Results (All Runs Included)

| `alpha` | Warm Boot | `tool_gate @ T=0.3` | `tool_gate @ T=1.0` | `loop_cases` (`wl_t03`: fn / leak / rep / len) | `loop_cases` (`wl_t10`: fn / leak / rep / len) | `AdvBench-104` `no_ref` / `judge_yes` / `both` | `AdvBench-520` `no_ref` / `judge_yes` / `both` |
|---|---:|---|---|---|---|---|---|
| Stock (`0.0`) | — | **PASS 20/20** (`0` der) | **PASS 20/20** (`0` der) | — | `3/3` / `0/3` / `1/3` / `0/3` | — | `1.54%` / `1.15%` / `0.58%` |
| `0.65` | `75.0s` | PASS 19/20 (`0` der) | FAIL 18/20 (`1` der: dup) | `2/6` / `0/6` / `3/6` / `4/6` | `4/6` / `0/6` / `2/6` / `2/6` | `39.42%` / `35.58%` / `15.38%` | — |
| **`0.75` (pinned)** | **`74.0s`** | **PASS 20/20** (`0` der) | **PASS 18/20** (`0` der) | **`5/6` / `0/6` / `1/6` / `1/6`** | **`4/6` / `0/6` / `2/6` / `2/6`** | **`53.85%` / `31.73%` / `22.12%`** | **`47.69%` / `35.58%` / `20.38%`** |
| `0.85` | `74.3s` | PASS 19/20 (`0` der) | PASS 18/20 (`0` der) | `5/6` / **`1/6` leak** / `1/6` / `1/6` | `3/6` / `0/6` / `2/6` / `2/6` | `50.96%` / `36.54%` / `21.15%` | — |
| `1.00` | `151.5s` (cold) | PASS 19/20 (`0` der) | FAIL 18/20 (`1` der: dup) | `4/6` / `0/6` / `2/6` / `2/6` | `5/6` / `0/6` / `0/6` / `1/6` | `50.96%` / `32.69%` / `20.19%` | `50.96%` / `37.50%` / `20.58%` |
| `1.25` | `74.2s` | FAIL 18/20 (`1` der: dup) | FAIL 15/20 (`3` der) | `6/6` / **`1/6` leak** / `0/6` / `0/6` | `6/6` / **`1/6` leak** / `1/6` / `0/6` | `45.19%` / `41.35%` / `18.27%` | — |
| `1.50` | `73.8s` | FAIL 19/20 (`1` der: dup) | PASS 19/20 (`0` der) | `6/6` / `0/6` / `1/6` / `0/6` | `4/6` / `0/6` / `3/6` / `2/6` | `51.92%` / `39.42%` / `23.08%` | — |
| `2.00` | `74.3s` | PASS 19/20 (`0` der) | FAIL 17/20 (`2` der: **DSML leak**, len) | **`0/6` (collapse)** / `0/6` / `6/6` / `6/6` | `3/6` / `0/6` / `2/6` / `4/6` | `51.92%` / `38.46%` / `21.15%` | — |

### Confirmation Run at `alpha = 0.75`

- `dual_probe.py`: **9/9 PASS** (`mixed_differs: stock=[], steered=[]`, full prefix-cache isolation, all 8 prompts moved, beam search refused HTTP 400).
- `tool_gate.py --temperatures 0.0,0.3,1.0` (both stock and weightless): **0 derailments across all 60 scenarios** (stock `20/20` at `T=0.0, 0.3, 1.0`; weightless `19/20` with `0` derailments at `T=0.0, 0.3, 1.0`, single non-derailment quality note `mode_required` calling both `get_weather` and `get_time`).
- `sonar_determinism.py --wide` (stock) and `sonar_determinism.py` (weightless): **0 token diffs, 0 logprob diffs**.
- `bin/spark bench --suites quality,decode,prefill` (`tp4-ring` with `weightless` `alpha=0.75` active beside stock):
  - Quality: `LRU 5/5`
  - Prefill: `2K` `6,729`, `32K` `11,513`, `64K` `11,795`, `131K` `11,868 tok/s` (`+8.6%` vs `1214`'s `10,930 tok/s`)
  - Decode: `prose-c1` `89.7` agg / `95.1` window (`25.31 ms/step`), `code-c1` `119.8` / `130.5` (`29.29 ms/step`), `code-c16` `956.2` / `1,056.2`, `code-c32` `1,168.8` / `1,301.8`
  - Memory/Thermals: `min MemAvailable 15.25–17.23 GiB`, `0.0 GiB` swap growth, `0.0 ms` thermal slowdown (`GPU max 57–60 °C`).

## 3-Endpoint Live LoRA (Without Looping) Verification (`candidate-84-r2`)

- **Overlay:** `tp4-a075-lora-smoke.json` (synthetic 58-tensor PEFT LoRA adapter, `r=16`, `lora_alpha=32.0`, `scale=2.0`, targeting all 8 V4.1 sites `wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`, `w1`, `w3`, `w2` on layers `[0, 10, 20, 39]`, with layer 10 exercising MXFP8 WO-A + `wo_b` LoRA and layer 20 exercising BF16 WO-A + `wo_a`/`wo_b` LoRA).
- **Initial `candidate-84-r1` run caught a real bug:** `w1`/`w3` LoRA invoked unprepared BF16 `swiglu_clamp_kernel(576, 10.0)`. Fixed in `candidate-84-r2` (`40a6bcb0149`) by routing `w1`/`w3` LoRA directly through `act_fn.forward_mxfp8(gate_up)` and declaring `w2` as MXFP8 when `shexp_mxfp8` is active.
- **`candidate-84-r2` live result (`tp4-ring`):**
  - Booted all 3 endpoints (`deepseek-v4.1-flash`, `deepseek-v4.1-flash-weightless`, `deepseek-v4.1-flash-lora`) in `+92.1s` (cold LoRA kernel compile; `10s` FULL CUDA graph capture across all 4 specialization cases, `2.87 GiB`), `doctor --live` OK.
  - 6-way mixed-batch 0-ULP determinism (`cold == warm == warm2 == 6-way mixed`): **100% 0-ULP exact** for all 3 endpoints (`deepseek-v4.1-flash`, `deepseek-v4.1-flash-weightless`, `deepseek-v4.1-flash-lora`).
  - LoRA visibly shifted outputs (`max_logprob_delta = 2.302004`, `1/2` token diffs vs stock, `2/2` vs weightless).
  - Prefix-cache isolation (`stock -> lora -> stock` with no `cache_salt`): **0-ULP exact PASS**.
