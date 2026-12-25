# Continue a cached image chat from its exact end

**Status: measured on `tp4-switched`, passed (`taken` into `candidate-90` `r10h`).** Base commit: `9192e5d2e86` (`exp/2026-12-24-candidate-90`, control image `spark-ds41f:exp-candidate-90-r10g`).

**One variable:** a request with images may continue from a saved prompt or answer end, and from the decoder's own whole blocks. Both skipped it before. Text requests run the same code as in `r10g`.

## Why

Since r9c a cached text chat continues from its exact end ([saved-prompt-end](../2026-12-24-saved-prompt-end/README.md)). A chat with one picture in it still went back to a block boundary, and at least 128 tokens, on every later turn, also when that turn was only words.

| Request with an image | `r10g` computes | Here |
|---|---:|---:|
| The same prompt again | 128 to 383 rows | 2 or 3 rows, or no model pass when it is alone in its step |
| The next chat turn, 128 new tokens or more | the new text and up to 255 cached rows | the new text and up to 5 cached rows |
| The next chat turn, fewer new tokens | 128 to 383 rows in all | the new text and up to 5 cached rows |

## Why images were left out

`7df11eb437f` restored decoder rows for text prompts only, and its record gives no reason. Its whole blocks are safe with images: vLLM puts each image's hash and place into the hash of every block it touches.

The tail past the last whole block is not hashed. It is compared by token ids, and every position of every image has the id 129264. The smallest image is 184 tokens, so a short question about a picture fits in one 256-token block. With the exclusion simply removed, the same question about another picture of the same size would have got the first picture's answer.

## Change

- `model/saved_ends.py`: an end also keeps which images its tail holds, with their first and last positions. A request shares an end only up to the first image that is not the same one in the same place. Two ends with equal tokens and other images are two ends.
- `model/ced_cache.py`: `_eligible` no longer refuses `mm_features`.

An image's identity is vLLM's own identifier, the one in its block hashes. Nothing changes in the worker, the kernels, vLLM or the recipe. vLLM already encodes an image only when a step computes one of its rows, at any starting row.

LoRA requests, prompt embeddings and prompt log-probabilities stay excluded. There is no switch.

## Checks

- Unit and package tests inside `spark-ds41f:exp-candidate-90-r10g`: `157/157` passed (`tests/v1/core/test_saved_ends.py`, `test_ced_cache.py`, and multimodal/prefix-cache tests).
- `check.py` asks about a red circle and a blue square of the same size at 12 places in a prompt (no whole block, across a block boundary, in whole blocks, and deep into an 8,000-word prompt). Each chat runs alone under its own cache salt, then both run in turns and concurrently (`other`, `repeat`, `next`, `crowd`) under one salt.

## Exact commands (`sp1`–`sp4`, `tp4-switched-dev`)

Interleaved two-boot comparison against `spark-ds41f:exp-candidate-90-r10g`, starting every boot from an empty KV cache:

```bash
bin/spark --cluster-config <profile> cluster start --replace --empty-kv-cache --apply
python3 experiments/2026-12-24-image-prompt-end/check.py http://127.0.0.1:8000
python3 experiments/2026-12-24-saved-prompt-end/check.py http://127.0.0.1:8000
bin/spark --cluster-config <profile> cluster stop --remove --apply
```

## Runs (25 December 2026, `sp1`–`sp4`)

### Image chat check (`experiments/2026-12-24-image-prompt-end/check.py`, 12 layouts)

| Run | `wrong` (`other` / `repeat` / `next` / `crowd`) | `missed` | `same_answer` | Computed tokens (`repeat` / `next`) | Median TTFT `cold`, s | Median TTFT `repeat`, s | Median TTFT `next`, s |
|---|---|---:|---:|---|---:|---:|---:|
| `r10g` boot 1 | `0 / 0 / 0 / 0` | 48 | 0 | `234.0 / 271.0` | 0.2462 | 0.2300 | 0.2482 |
| `r10g` boot 2 | `0 / 0 / 0 / 0` | 48 | 0 | `234.0 / 271.0` | 0.2555 | 0.2314 | 0.2471 |
| **Change 1 boot 1** | **`0 / 0 / 0 / 0`** | **0** | **0** | **`2.0 / 19.0`** | **0.2489** | **0.0627** | **0.1202** |
| **Change 1 boot 2** | **`0 / 0 / 0 / 0`** | **0** | **0** | **`2.0 / 19.0`** | **0.2491** | **0.0632** | **0.1160** |

### Text prompt-end check (`experiments/2026-12-24-saved-prompt-end/check.py`, 24 lengths)

| Run | `wrong` (`repeat` / `near` / `short` / `next` / `crowd`) | 64 tok (`no_pass`), s | 256 tok (`no_pass` / `pass`), s | 8,192 tok (`no_pass` / `pass`), s | 32,768 tok (`no_pass` / `pass`), s |
|---|---:|---:|---|---:|---:|
| `r10g` boot 1 | `0 / 0 / 0 / 0 / 0` | 0.0465 | `0.0464 / 0.0763` | `0.0378 / 0.0803` | `0.0439 / 0.0788` |
| `r10g` boot 2 | `0 / 0 / 0 / 0 / 0` | 0.0464 | `0.0467 / 0.0768` | `0.0344 / 0.0796` | `0.0424 / 0.0781` |
| Change 1 boot 1 | `0 / 0 / 0 / 0 / 0` | 0.0463 | `0.0468 / 0.0756` | `0.0335 / 0.0808` | `0.0452 / 0.0797` |
| Change 1 boot 2 | `0 / 0 / 0 / 0 / 0` | 0.0451 | `0.0460 / 0.0755` | `0.0378 / 0.0791` | `0.0428 / 0.0813` |

### Memory (`MemAvailable`, GiB across `spark-0009`..`spark-0012`)

- `r10g` idle: `11.04, 12.83, 12.10, 12.79` (boot 1) and `11.06, 12.78, 12.05, 12.75` (boot 2).
- Change 1 idle: `11.02, 12.57, 11.95, 12.61` (boot 1) and `10.93, 12.72, 11.97, 12.78` (boot 2).
- Change 1 after both checks: `10.32, 12.11, 11.34, 12.09` (boot 1) and `10.21, 12.13, 11.35, 12.10` (boot 2).

## Conclusion

**Taken into `candidate-90` (`r10h`).** Zero wrong answers across all four interference modes (`other = 0`), zero missed ends (`0` vs `48` on `r10g`), `repeat` first-token time drops from `0.230–0.231 s` to `0.063 s` (`3.7x` faster), `next`-turn first-token time drops from `0.247–0.248 s` to `0.116–0.120 s` (`2.1x` faster), and text cached-end latencies stay unchanged.
