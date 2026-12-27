# Does the BOS collapse need BOS within 128 tokens?

**Question (owner, 2026-12-27):** new reports say the BOS problem happens only on shorter text. Is that true for
our engine, and would it let the fix (hold a sampled token one step, reject it if it is a sink) cost less?

**Hypothesis.** On DeepSeek-V4.1-Flash-1214 a position's prediction turns into the BOS-only prior only while the
BOS that starts the sequence is inside the 128-token sliding window, so at a distance of at most 128 or 129.
One flat position past that, in ordinary or in repetitive text, falsifies it as a rule for skipping the check.

**Variable.** None in the engine: the r6 image unchanged ([tp1.json](tp1.json)), read through requests. Base commit
425c63ad722. One Spark (sp3), so nothing else is taken.

**Runs.** [probe.py](probe.py) `sweep`, `edge` and `answer`, and [short.py](short.py); outputs in [runs/](runs), tables from
`python3 report.py runs/*.jsonl`. One boot. `scan`, `live` and `ttft` are in the probe but were not run, and `repeat` and the
code and Chinese parts of `sweep` were stopped early: `edge` had already answered the question.

## Result: false. There is no distance past which the check can be skipped

"Flat" means the next-token distribution is the BOS-only prior: at least 5 of its top 10 are the prior's and no token
has half the mass. Distance is from the BOS to the last prompt token.

| Text between the BOS and the request | reply read | 0–128 | 129–384 | 385–1,024 | 1,025–4,200 | furthest flat |
|---|---|---:|---:|---:|---:|---:|
| ` blue` repeated | `Hello! How can` | 14/14 | 0/14 | 0/4 | 0/4 | 128 |
| ` blue` repeated | `{"ok":` | 14/14 | **33/94** | 0/208 | 0/4 | 378 |
| ` data` repeated | `{"ok":` | – | **4/20** | 0/49 | 0/44 | 261 |
| ` red` repeated | `{"ok":` | – | **2/20** | **1/49** | 0/44 | 404 |
| ` 0` repeated | `{"ok":` | – | **2/20** | **4/49** | 0/44 | 560 |
| ` the` repeated | `{"ok":` | – | **5/20** | **19/49** | **5/114** | **3,154** |
| ` ok`, ` very` repeated | `{"ok":` | – | 0/40 | 0/98 | 0/88 | – |
| six documents of this repository | `{"ok":` | – | 0/72 | 0/162 | 0/126 | – |

- The failing request is `<bos><System>Reference.`, one word repeated, then `Output {"ok":true}` with the reply read after
  `{"ok":`. The furthest flat point is **3,154 tokens** from the BOS (` the`). ` blue` stops at 378, ` red` at 404, ` 0` at
  560, ` the` thins out after 1,184 and comes back once at 3,154. None of these is a multiple of the 128-token window.
- The public result (flat to 128, sharp from 129) reproduces exactly with its own text, ` blue` and `Hello! How can`.
  The edge is a property of that text. The same filler with the JSON reply is flat well past it.
- It is still the BOS: with a space in its place, none of the 52 flat points tested is flat, and `true` has 94.8% or more.
- It is not only the raw probe. Left to write the answer itself, the engine met the collapse in 57 of 58 replies to
  these prompts, as far out as 3,154. The hold acted in each, and none of the 58 is the JSON asked for.
- Ordinary text did not do it past 130: 0 of 360 points in six documents, and 0 of 234 in `sweep` (prose, numbers,
  chat turns, ` very`, ` a`, newlines, and part of the code and Chinese texts). A second BOS 2,000 tokens in: 0 of 63
  at any distance. That bounds how often it happens; it is not a rule the engine can apply, because nothing separates
  the two kinds of text before the token is sent.

**Conclusion.** The hold stays for every token. A cut-off would let the collapse through on repetitive prompts, and any
value would be a guess. The change that sends tokens at once past a limit was drafted and is not built.

## Also seen: the fix breaks very short JSON replies

[short.py](short.py) sends 48 exact-copy requests (10 to 22 prompt tokens, thinking off, one greedy and two sampled seeds). The
collapse was caught in 20 and 19 of those replies are wrong; the 28 without an event all contain the right text. Typical:
`Output {"ok":true}` gives `{"ok”:true}`. The token rejected is `":`, which is the right one: it is flagged because the
row that reads it collapses. The next alternate avoids the collapse and spells the JSON wrong. This branch
changes nothing in the engine, so the image does this as built; there is no arm with the detector off to compare.
