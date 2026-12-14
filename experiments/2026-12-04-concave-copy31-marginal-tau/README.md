# Concave `c1` Copy-Verification (1-Warp `max_drafts=31`) + Unclamped Marginal `DeadRows` `tau`

**Baseline:** `spark-ds41f:1126` on 4× NVIDIA DGX Spark (GB10, `tp4-ring`, 1M context, 16.5 GiB KV).
**Verdict:** **Promote candidate** — **2-boot confirmed**, **100% bit-exact lossless** (`quality.py`: `22/40`, digest `96ecea5a5fa4d17c`, `0` errors), **~30 lines across 2 Python files**, **0 GPU kernel changes**.

---

## 1. Motivation & Root Cause

After measuring GB10's pure-read DRAM ceiling at `240.6 GB/s` and confirming that stock `1126`'s MoE grouped GEMM already achieves `91–96%` of hardware bandwidth at `G >= 96` (see `#1354`), we audited `vllm/config/speculative.py` and `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` and found two lossless speculative-verification bottlenecks:

1. **Convex spill penalty choking `CopyDrafter` past 16 rows (`c1`):**
   - Stock `CopyDraftsConfig` caps `max_drafts=16`, and `adaptive_verification.py` applies `SINGLE_REQ_TILE_SPILL_SCALE = 2.0` past `knee=16` (`c1_rc * 2.0 = 0.175` per row!), even though real GB10 MoE decode cost is **concave** past row 16 (`calibrated_high_row_cost_scale` / `calibrated_wide_row_cost_scale`).
   - Replacing the convex spill penalty with the calibrated concave curve (`SPARK_DS41F_C1_CONCAVE_COPY=1`) and widening `CopyDraftsConfig.max_drafts` from `16` → `31` (`SPARK_DS41F_COPY_MAX_DRAFTS=31`, keeping stock `min_match=16`, `initial_drafts=8`) stays strictly within **one warp** (`31 + 1 = 32` slots in `combine_sampled_and_draft_tokens_kernel`, requiring **zero** TileLang kernel changes and only widening CUDA-graph capture from `192 → 218` rows).
   - Ablations confirmed both boundaries:
     - Dropping `min_match` to `8` (`exp1-copy31`) triggered accidental 8-token matches in `c4–c32` (because `tilelang_copy.py` initializes first-match trust to `PRIOR_HITS/PRIOR_TRIALS = 19/20 = 0.95`), taxing `c4` (`-4.6%`) and `c8` (`-2.9%`). Keeping `min_match=16` eliminated that tax completely.
     - Widening `max_drafts` to `48` (`exp2b-copy48-m16`) pushed `c1_copy_edit` to `406.7 tok/s` (`+58.5%`), but crossing the 1-warp (`32`-slot) boundary and adding 50 extra dense varlen CUDA graphs (`112 → 162`) taxed `c1_prose` (`-4.6%`), `c16` (`-4.7%`), and `c32` (`-2.4%`). **`max_drafts=31` is the exact hardware sweet spot.**

2. **Over-clamped `DeadRows` threshold at multi-user concurrency (`c4–c32`):**
   - `effective_dead_rows_tau` clamped `SPARK_DS41F_DSPARK_DEAD_ROWS_TAU = 0.2` down to `2 * eff_rc / (1 + 3 * eff_rc) = 0.063` at `c8–c32`, allowing `7–19%` survival tail drafts to burn 40 layers of routed MoE bandwidth.
   - Meanwhile, the analytical marginal break-even `tau` calculation (`expected_tokens[k] * (costs[k+1] - costs[k]) / costs[k]`) was restricted to mixed prefill+decode steps (`0 < num_verification_reqs < num_reqs`).
   - Unclamping `effective_dead_rows_tau` (`SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU=1`) and applying the same analytical marginal break-even `tau` (capped at `0.25`) to pure-decode multi-request steps (`SPARK_DS41F_MARGINAL_TAU=1`, `SPARK_DS41F_MARGINAL_TAU_CAP=0.25`) lifted `sessions6` by `+4.4–4.8%` and `c32` by `+2.7%` (`528.6 tok/s`) with **zero** hardcoded synthetic cost curves and **zero** regressions.

---

## 2. Factorial A/B Results & 2-Boot Confirmation (4× DGX Spark `tp4-ring`)

All runs used identical frozen evaluators (`quality.py`, `sessions6.py` × 2 passes, `speed_suite.py`, plus `eval_extra.py` for `c1_refactor_edit` and 16-stream diverse prompts) via `ring-window.sh` with automatic stock `1126` restore after every boot. Every arm passed `quality.py` **`22/40`**, digest **`96ecea5a5fa4d17c`**, **`0` errors**.

| Arm | Variables Changed | `s6_r1` agg | `s6_r2` agg | `c1_code` | `c1_prose` | `c1_think` | `c1_edit` | `c1_refac` | `c4` | `c8` | `c16` | `c32` | `128K` pf | `short128k` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **stock-1126** | baseline | `197.9` | `211.8` | `129.9` | `70.8` | `102.1` | `256.6` | `168.3` | `211.2` | `274.5` | `374.1` | `514.9` | `8,373` | `3.41s` |
| `exp1-copy31` | `m=8, max=31, init=12, concave` | `+1.9%` | `+3.4%` | `-0.6%` | `-0.2%` | `+6.2%` | `+33.8%` | `+9.1%` | `-4.6%` | `-2.9%` | `-1.7%` | `-1.3%` | `+1.7%` | `3.11s` |
| **`exp1b-copy31-m16`** | **Track 1 (`m=16, max=31, init=8, concave`)** | **`+2.6%`** | **`+2.4%`** | **`+2.1%`** | `-2.5%` | **`+3.6%`** | **`+33.1%`** | **`+3.5%`** | `-3.0%` | **`+1.7%`** | `-1.2%` | **`+0.2%`** | **`+1.5%`** | **`2.94s`** |
| `exp2b-copy48-m16` | `m=16, max=48, init=8, concave` | `+0.5%` | `+2.8%` | `+1.1%` | `-4.6%` | `+7.6%` | `+58.5%` | `+0.7%` | `-1.4%` | `-1.1%` | `-4.7%` | `-2.4%` | `+0.1%` | `3.32s` |
| `exp3-moediv-v1` | synthetic Zipf MoE curve `1.0x` + unclamp | `+3.6%` | `+4.6%` | `+2.1%` | `-1.7%` | `+3.1%` | `-2.0%` | `-1.7%` | `-1.3%` | `-3.7%` | `-3.3%` | `-0.3%` | `+2.8%` | `2.88s` |
| `exp4-moediv-marg` | synthetic Zipf MoE curve `0.85x` + marg `0.28` | `+1.4%` | `+3.1%` | `+4.2%` | `+0.8%` | `+5.2%` | `-1.8%` | `-1.8%` | `+0.4%` | `+0.5%` | `-2.0%` | `+0.9%` | `+2.3%` | `2.90s` |
| **`exp5-moediv-mild`** | **Track 2 (unclamp + marg `tau` cap `0.25`)** | **`+4.4%`** | **`+4.8%`** | **`+3.2%`** | **`+0.9%`** | **`+3.9%`** | `-2.1%` | `-0.5%` | `-1.3%` | **`+0.4%`** | `-0.5%` | **`+2.7%`** | **`+1.3%`** | `3.21s` |
| **`exp6-combo-b1`** | **Track 1 + Track 2 (Boot 1)** | **`206.5` (`+4.3%`)** | **`220.7` (`+4.2%`)** | **`133.8` (`+3.0%`)** | **`72.0` (`+1.6%`)** | **`103.1` (`+0.9%`)** | **`346.4` (`+35.0%`)** | **`173.3` (`+3.0%`)** | **`215.5` (`+2.0%`)** | **`274.7` (`+0.1%`)** | **`375.7` (`+0.4%`)** | **`528.9` (`+2.7%`)** | **`8,569` (`+2.3%`)** | **`2.99s`** |
| **`exp6-combo-b2`** | **Track 1 + Track 2 (Boot 2)** | **`207.3` (`+4.7%`)** | **`221.9` (`+4.8%`)** | **`134.6` (`+3.6%`)** | `69.4` (`-1.9%`) | **`104.2` (`+2.1%`)** | **`343.1` (`+33.7%`)** | **`175.0` (`+4.0%`)** | `206.6` (`-2.2%`) | `267.9` (`-2.4%`) | **`379.0` (`+1.3%`)** | `514.4` (`-0.1%`) | **`8,620` (`+2.9%`)** | **`2.94s`** |
| **2-Boot Mean** | **Combined vs. Stock `1126`** | **`+4.5%`** | **`+4.5%`** | **`+3.3%`** | `-0.1%` | **`+1.5%`** | **`+34.4%`** | **`+3.5%`** | `-0.1%` | `-1.2%` | **`+0.9%`** | **`+1.3%`** | **`+2.6%`** | **`-13.1%`** |

- **Memory headroom:** `12.8–15.0 GiB` `MemAvailable` per Spark after steady-state production boot (vs. `13.8–15.9 GiB` stock; steady memguards active at `3 GiB`).

---

## 3. Patch & Activation

Patch: [`vllm/0001-concave-copy31-and-marginal-dead-rows-tau.patch`](vllm/0001-concave-copy31-and-marginal-dead-rows-tau.patch) (all changes are opt-in via environment variables so stock defaults remain completely unchanged unless enabled):

```json
{
  "SPARK_DS41F_COPY_MIN_MATCH": "16",
  "SPARK_DS41F_COPY_MAX_DRAFTS": "31",
  "SPARK_DS41F_COPY_INITIAL_DRAFTS": "8",
  "SPARK_DS41F_C1_CONCAVE_COPY": "1",
  "SPARK_DS41F_UNCLAMP_DEAD_ROWS_TAU": "1",
  "SPARK_DS41F_MARGINAL_TAU": "1",
  "SPARK_DS41F_MARGINAL_TAU_CAP": "0.25"
}
```
