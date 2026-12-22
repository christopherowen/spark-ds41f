# Resume a copy right after an edit

**Status: measured on GB10 and 2-boot `tp4-ring` file-rewrite traffic; dropped (`31c4a3e2690`).** Base commit: `e3dc0367d35` (`candidate-88-performance` `r4`).

**One variable:** what `copy_apply` proposes when a request has no suffix match. It was DSpark's block alone.

## Why

When a reply repeats a file or an earlier passage and changes a few tokens, the copy stops at the change. The context then has to repeat eight source tokens before the splice works again, and sixteen before a full copy does. The drafter already keeps the place the last full copy read from, so the source's next tokens are known much earlier.

## Change

Only requests with no match of eight tokens or more, and with a full copy earlier in the request, are affected. `copy_apply` scores the 320 source positions from the last copy's source:

- one point for each context token that matches backwards, up to eight;
- one point for each leading DSpark draft that matches forwards;
- three points if the position is the copy's own place shifted by an edit of at most two tokens, after sixteen matching ones.

From five points, the best position's tokens go into DSpark's block by the existing splice: only where DSpark's confidence is under 0.80, and only over its valid drafts. No rows are added, and the allocation and the copy state do not change. The target still checks every draft, so greedy text cannot change.

The scan runs in the launch that already follows DSpark, with one warp a request.

## Checks

No CUDA here, so the kernel's Python source ran on the CPU, one thread for each GPU thread, in place of the compiled kernel:

- 5,601 random requests at block 5 and 7 gave the same proposals as the written rule;
- the new tests in `tests/v1/spec_decode/test_copy_drafts.py` pass that way: a changed, an added and a dropped token, a long rewrite, no evidence, no cursor, no valid draft, and the proposer end to end.

The generated CUDA has not been compiled, and the tests have not run on a GPU.

## Offline replay

`replay_edits.py` treats past commits of this repository as "rewrite this file" replies and counts decode steps with and without the change. DSpark is simulated: each draft is right with a fixed chance. Tokens are words and punctuation, not the model's. The score threshold and the window were chosen on these same files, so the figures lean in the change's favour.

| Files | Assumed drafter accuracy | Steps | With resume | Change | Worst file |
| --- | --- | ---: | ---: | ---: | ---: |
| 60 Python files | moderate | 27,666 | 27,137 | -1.91% | +2.72% |
| 60 other Python files | moderate | 32,457 | 31,837 | -1.91% | +0.46% |
| 40 Markdown files | moderate | 17,014 | 16,753 | -1.53% | +0.22% |
| 60 other Python files | high | 28,392 | 28,292 | -0.35% | +0.89% |

"Moderate" gives the five drafts chances of 0.70, 0.54, 0.50, 0.53 and 0.50; "high" gives 0.85, 0.80, 0.78, 0.76 and 0.75. Both are assumptions.

```sh
python3 -I replay_edits.py <repository> --files 60 --out replay/python-1.json
python3 -I replay_edits.py <repository> --files 60 --skip 60 --out replay/python-2.json
python3 -I replay_edits.py <repository> --files 40 --pattern '*.md' --out replay/markdown.json
python3 -I replay_edits.py <repository> --files 60 --skip 60 --accept 0.85 0.80 0.78 0.76 0.75 --out replay/python-2-accurate-drafter.json
```

The files are picked from the history of the checked-out commit, so a later checkout picks others.

## What to expect

A small gain on replies that rewrite code or text, and close to none elsewhere. [Copy drafter reach](../2026-11-17-copy-drafter-reach/README.md) found that shorter minimum matches lose on agent traffic. This rule differs in that it needs an earlier full copy and asks DSpark to agree, but it has not been replayed on that traffic.

## Costs

Up to 320 positions a request to score, after DSpark, on steps where the request has no match. The kernel's time is not known.

## To measure

1. The kernel tests on a node, then `copy_apply`'s time with and without a cursor at 1, 16 and 32 requests.
2. `screen.json`: ordinary traffic must not slow down.
3. No suite has file-rewrite replies. A new one is needed: a file in the prompt, a small change asked for, the whole file as the reply, one stream and eight. Record tokens a step and decode speed.

## Results

### Gate 1 — Standalone GB10 kernel tests & `copy_apply` overhead (`dgx4`)
- `pytest tests/v1/spec_decode/test_copy_drafts.py`: **`63/63` passed** on GPU (`128`-thread TileLang kernel compiled cleanly).
- Standalone `copy_apply` overhead with active cursor (320-position scan when no `>= 8`-token suffix match exists): `+2.86 us/step` (`19.7 -> 22.6 us` at `32` requests).

### Gate 2 — Live `tp4-ring` whole-file rewrite A/B (`DeepSeek-V4.1-Flash-1214` + real `DSpark`)
Measured across two boots against `r4` control on real whole-file Python rewrite prompts (`temperature=0`, full file returned after a small requested edit):
- **`c = 1` (`4` edited Python files, `6,400` output tokens):** **`0 / 276` steps saved** (`276` steps on both `r4` control and `copy-resume`; `369.90 -> 367.12 tok/s`, **`-0.75%`**).
- **`c = 8` (`8` concurrent edited Python files, `12,800` output tokens):** **`1 / 610` steps saved** (`610 -> 609` steps; `876.13 -> 869.81 tok/s`, **`-0.72%`**).

Why offline simulation overestimated the gain: real `DSpark` on `1214` already predicts post-edit tokens with `> 0.80` confidence (blocking the low-confidence splice) until the standard 8-token / 16-token suffix match resumes naturally within 1–2 steps. **Conclusion: drop (`copy_drafts.py`, `tilelang_copy.py`, and `test_copy_drafts.py` reverted in `31c4a3e2690`).**
