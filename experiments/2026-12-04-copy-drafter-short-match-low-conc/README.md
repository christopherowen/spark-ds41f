# Low-Concurrency (`num_reqs <= 2`) `min_match=8` `CopyDrafter` Gating

**Baseline:** `spark-ds41f:1126` + PR `#1361` (1-warp `max_drafts=31` concave `c1` + unclamped marginal `DeadRows` `tau`) on 4× NVIDIA DGX Spark (GB10, `tp4-ring`, 1M context, 16.5 GiB KV).
**Verdict:** **2-boot confirmed, 100% bit-exact lossless** (`quality.py`: `22/40`, digest `96ecea5a5fa4d17c`, `0` errors), **1 Python file (`copy_drafts.py`), 0 TileLang/CUDA kernel edits**.

---

## 1. Motivation & Root Cause

In `#1361`'s ablations, lowering `CopyDraftsConfig.min_match` globally from `16` → `8` (`exp1-copy31`) lifted `c1_refactor_edit` (`+9.1%` vs `+3.5%` at `min_match=16`) and `c1_thinking` (`+6.2%`), **but** regressed multi-user `c4` (`-4.6%`) and `c8` (`-2.9%`).

Inspection of `tilelang_copy.py` revealed why:
- Every first copy match is initialized with `PRIOR_HITS / PRIOR_TRIALS = 19.0 / 20.0 = 0.95` confidence.
- At `c4–c32`, accidental 8-token repeated phrases across normal concurrent prompts triggered `0.95`-trusted copy proposals that stole verify rows from DSpark (`AV_TRACE` logged `max_elig=24`, `sched=99` at `c16` and `sched=179` at `c32`).

### Fix (Zero Kernel Changes)
Because `CopyDrafter._prepare()` runs eagerly per step with the exact Python batch size `num_reqs = idx_mapping.shape[0]`, and `tilelang_copy.copy_match` / `copy_alloc` already key their compiled kernels on `(min_match, lookahead, ...)`:
- Allocate a tiny 24 KB `sources_short` buffer (`(max_reqs, CHUNKS, num_levels(short_min_match))`) and pre-warm both `min_match=16` and `short_min_match=8` kernels in `register_warmups()`.
- When `num_reqs <= SPARK_DS41F_COPY_SHORT_MAX_REQS` (`2`), dispatch `min_match=8, initial_drafts=12` (capturing shorter code-refactor and thinking repeats at `c1`/`c2`).
- When `num_reqs > 2` (`c4`, `sessions6`, `c8`, `c16`, `c32`), execute the **exact stock `min_match=16, initial_drafts=8` path** — zero multi-user tax.
- Default-off unless `SPARK_DS41F_COPY_SHORT_MIN_MATCH` is set.

---

## 2. Factorial A/B & 2-Boot Confirmation (4× DGX Spark `tp4-ring`)

All runs passed `quality.py` **`22/40`**, bit-exact digest **`96ecea5a5fa4d17c`**, **`0` errors** (`MemAvailable` `13.65–15.67 GiB` per Spark, cached boot `+115.8s`).

| Arm | Copy Match Policy | `s6_r1` agg | `s6_r2` agg | `c1_code` | `c1_prose` | `c1_think` | `c1_edit` | `c1_refac` | `c4` | `c8` | `c16` | `c32` | `128K` pf | `short128k` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **stock-1126** | global `m=16, max=16, init=8` | `197.9` | `211.8` | `129.9` | `70.8` | `102.1` | `256.6` | `168.3` | `211.2` | `274.5` | `374.1` | `514.9` | `8,373` | `3.41s` |
| `exp1-copy31` | global `m=8, max=31, init=12` | `+1.9%` | `+3.4%` | `-0.6%` | `-0.2%` | `+6.2%` | `+33.8%` | `+9.1%` | `-4.6%` | `-2.9%` | `-1.7%` | `-1.3%` | `+1.7%` | `3.11s` |
| `exp6-combo` *(2-boot mean, `#1361`)* | global `m=16, max=31, init=8` | `+4.5%` | `+4.5%` | `+3.3%` | `-0.1%` | `+1.5%` | `+34.4%` | `+3.5%` | `-0.1%` | `-1.2%` | `+0.9%` | `+1.3%` | `+2.6%` | `2.96s` |
| `exp7a-short8-init8` | `#1361` + `nreq<=2: m=8, init=8` | `+3.7%` | `+4.6%` | `+5.0%` | `+1.1%` | `+4.3%` | `+33.2%` | `+13.8%` | `+3.2%` | `-0.4%` | `221.1`* | `+2.0%` | `+2.8%` | `2.90s` |
| **`exp7b-short8-init12` (Boot 1)** | **`#1361` + `nreq<=2: m=8, init=12`** | **`205.7` (`+3.9%`)** | **`222.3` (`+5.0%`)** | **`142.3` (`+9.5%`)** | `70.5` (`-0.5%`) | `102.2` (`+0.1%`) | **`347.1` (`+35.2%`)** | **`180.2` (`+7.1%`)** | **`215.1` (`+1.8%`)** | **`279.3` (`+1.7%`)** | **`374.9` (`+0.2%`)** | **`523.4` (`+1.7%`)** | **`8,709` (`+4.0%`)** | **`2.88s`** |
| **`exp7b-short8-init12` (Boot 2)** | **`#1361` + `nreq<=2: m=8, init=12`** | **`212.4` (`+7.3%`)** | **`223.8` (`+5.7%`)** | `129.6` (`-0.2%`) | `68.4` (`-3.4%`) | **`108.8` (`+6.6%`)** | **`345.1` (`+34.5%`)** | **`181.6` (`+7.9%`)** | **`213.2` (`+0.9%`)** | **`283.2` (`+3.2%`)** | **`381.6` (`+2.0%`)** | **`540.9` (`+5.0%`)** | **`8,732` (`+4.3%`)** | **`2.95s`** |
| **`exp7b` 2-Boot Mean** | **vs. Stock `1126`** | **`+5.6%`** | **`+5.3%`** | **`+4.7%`** | `-1.8%` | **`+3.3%`** | **`+34.9%`** | **`+7.5%`** | **`+1.4%`** | **`+2.5%`** | **`+1.1%`** | **`+3.4%`** | **`+4.1%`** | **`-14.4%`** |

*\*`exp7a` had a single one-off `c16` stall (`221.1`), while `c16_diverse_prose` (`245.6`), `c16_diverse_code` (`345.3`), `c32` (`525.0`), and both `exp7b` boots (`374.9` and `381.6`) ran cleanly.*

---

## 3. Patch & Activation

Patch: [`vllm/0001-copy-drafter-low-conc-short-match.patch`](vllm/0001-copy-drafter-low-conc-short-match.patch) (opt-in env vars, designed to stack cleanly on top of `#1361` or stand alone on stock `1126`):

```json
{
  "SPARK_DS41F_COPY_SHORT_MIN_MATCH": "8",
  "SPARK_DS41F_COPY_SHORT_MAX_REQS": "2",
  "SPARK_DS41F_COPY_SHORT_INITIAL_DRAFTS": "12"
}
```
