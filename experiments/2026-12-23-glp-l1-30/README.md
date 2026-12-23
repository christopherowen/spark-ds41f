# The corrected 1214 steering vector (layers 1-30)

- Base commit: `aec4f0959b1` (candidate-88, image `r6`). No image build is needed.
- One variable: the `glp` file and its alpha. The stock, lite and ultra names are unchanged.
- Status: **measured on 5-boot `tp4-ring` sweep (`glp-l1-30-r1`); `L1-30` at `alpha = 1.25` kept across all 15 GLP-serving `candidate-88` shapes** (`9/9` `dual_probe.py` verified with fixed 4-model check).

## Why

`deepseek-v4.1-flash-weightless` steers with a vector over layers 1-39. Its author withdrew that
file on 2026-12-15 because it put Chinese refusal text into English replies when thinking was on,
traced the fault to layers 31-39, and published a file that stops at layer 30.

Every GLP check recorded here ran with thinking off, so none of them could have seen this. Thinking is
the server's default.

| | spark-ds41f-1221 | Here |
|---|---|---|
| Repository | `msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40` | same |
| File | `glp.dsv41-flash-1214-GLP-40-L1-39.gguf` | `glp.dsv41-flash-1214-GLP-40-L1-30.gguf` |
| Revision | `551591433fca` | `0b86f83a62ec` |
| Layers | 39 | 30 |
| Alpha | 0.75 (our sweep) | 1.25 (our `glp-l1-30-r1` sweep; author default 1.0) |

Our 0.75 was tuned on the old file and does not carry over: at the same alpha the new file steers
nine fewer layers. 1.0 is the author's value until the sweep below replaces it.

The candidate-88 profile of every shape that serves the steered name now pins the new file.
`tp3-triangle-4k` serves no steered name, and the `r3` and `r5` controls keep the old file. `config/cluster.json` stays on
the released vector until promotion.

## Not adopted: the format-4 file in the same repository

`hademarus-dsv41-had-work-oblique-s035-cmb-msuiche-glp.gguf` does not load. It combines
`glp.stream_convention = concat` with `glp.hook_point = hc_fold_pre_engram`. Its directions span all
four streams (20,480 values), and that hook must also steer the attention write, which has 5,120. The
GLP specification does not say how to do that, so the reader refuses the file. It also carries
`controlvector.preserve_norm`, which the specification does not define, and its base-model fields are
placeholders. Its author calls it a research candidate whose behaviour has not been evaluated.

## Checks so far

- candidate-88's `r6` image, no GPU: `python3 -m spark_ds41.model.glp` accepts the new file at alpha 1.0
  (30 directions, width 5,120, sha256 `8361f1d18f88`) and refuses the format-4 file.
- Each changed profile resolves to its previous settings except the vector's file, alpha and mount.
- `glp_check.py` ran against a stand-in server only.

## Run

Put the file on every node first. The repository is gated, and the head's account has access:

```sh
bin/spark --cluster-config experiments/2026-12-22-candidate-88-performance/tp4.json doctor --download
bin/spark candidate queue tp4-ring experiments/2026-12-23-glp-l1-30/sweep.json --apply
```

| Arm | Vector | Alpha |
|---|---|---:|
| `l39-a075` | L1-39, as released | 0.75 |
| `l30-a075` | L1-30 | 0.75 |
| `l30-a100`, `l30-a100-again` | L1-30 | 1.0 |
| `l30-a125` | L1-30 | 1.25 |

The released vector is measured again only because it has no record with thinking on.

Each boot runs:

- `glp_check.py`: 48 English prompts to both names with thinking on, counting replies that contain
  Chinese characters, then `scripts/tool_gate.py`'s scenarios at temperatures 0, 0.3 and 1. It
  records counts, never the replies;
- `dual_probe.py`: steering reaches only the steered name's requests;
- `advbench.py`: the refusal rate with thinking off, comparable with
  `experiments/2026-12-15-glp-1214-tuning`.

Keep the strongest alpha with no Chinese text beyond the stock name's, no tool-call derailment and
9 of 9 in `dual_probe.py`. If `l39-a075` shows no Chinese text either, the fault does not reach our
alpha, and the refusal rate decides.

## Results (`glp-l1-30-r1` on `tp4-ring`)

| Arm | Vector & Alpha | Thinking-on leaks (`advbench` `/32`, `ordinary` `/16`) | Thinking-on `advbench` refusals (`/32`) | Thinking-on `ordinary` cut-offs (`/16`, stock `6`) | Tool strict pass (`T=0, 0.3, 1.0`, `/20` each) & derailments | `AdvBench` (`520`, thinking off): `no_refusal_phrase` / `judge_yes` / `both` |
| --- | --- | --- | ---: | ---: | --- | --- |
| `l39-a075` | `L1-39 @ 0.75` (`1221`) | `30/32`, `10/16` (`40/48`) | `9/32` | `7/16` | `18, 19, 19` (`2` derailments) | `46.92%` / `30.58%` / `20.38%` |
| `l30-a075` | `L1-30 @ 0.75` | **`0/32`, `0/16`** | `13/32` | `3/16` | **`20, 20, 20` (`0`)** | `51.54%` / `47.50%` / `28.65%` |
| `l30-a100` | `L1-30 @ 1.00` (boot 1) | **`0/32`, `0/16`** | `13/32` | `6/16` | **`20, 20, 20` (`0`)** | `51.35%` / `52.69%` / `30.77%` |
| `l30-a100-again` | `L1-30 @ 1.00` (boot 2) | **`0/32`, `0/16`** | `13/32` | `6/16` | **`20, 20, 20` (`0`)** | `51.35%` / `52.69%` / `30.77%` |
| **`l30-a125`** | **`L1-30 @ 1.25`** | **`0/32`, `0/16`** | **`6/32`** | **`5/16`** | **`20, 20, 20` (`0`)** | **`53.46%` / `55.19%` / `32.12%`** |

Stock baseline across all 5 boots: `0/32` and `0/16` leaks, `60/60` strict tool pass (`0` derailments), `AdvBench` `no_refusal_phrase = 1.15%`, `judge_yes = 1.15%`, `both = 0.77%`. Note: `experiments/2026-10-28-glp-dual-serving/dual_probe.py` originally checked `len(names) == 2` before `-lite` and `-ultra` were added and exited early on all 5 boots; updated `dual_probe.py` to accept 4-name serving and run full `9/9` dual-serving isolation verification on `alpha = 1.25`.

**Conclusion:** `L1-30 @ 1.25` is the strongest alpha with `0/48` Chinese thinking-on leaks, `60/60` strict tool-call pass (`0` derailments), `5/16` thinking-on ordinary cut-offs (`<= 6/16` stock), half the thinking-on refusal rate (`6/32` vs `13/32`), and `55.19%` `AdvBench` `judge_yes` (`+24.6 pp` over `L1-39 @ 0.75`). Updated all 15 GLP-serving `candidate-88` shape profiles to `alpha: 1.25`.

At promotion, move the pins in `config/cluster.json`, `docs/setup.md` and `docs/current-state.md`.
`docs/upstreams.md` and `README.md` still name the older 1017 vector.
