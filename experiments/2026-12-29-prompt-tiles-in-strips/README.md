# A prompt alone takes its expert tiles in strips, four Sparks

**Status:** written on 29 December 2026, unit tests and a run on the ring still to come. Not merged.

**Base:** `5c9e62703d6` (`exp/2026-12-29-kernels-for-the-ring`). **One variable:** which tiles the experts take in a step of 258 to 409 rows that holds no answering request.

## Why

A prompt of a few hundred uncached rows is common: the new turn of a conversation. Its text returns to the same experts, so 16-row tiles read them again and again. 96-row tiles need a fifth to a quarter fewer.
`exp/2026-12-29-prompt-expert-tiles` timed them twice on one node, three recorded texts, cold: written in four column strips, all 33 texts from 258 rows on gain, 1.8 to 10.2% of the experts' time, 83 to 309 us a layer.
Beside decode rows they are level or lose (up to 2.6%), and a decode step loses up to 3.5%. So only a prompt alone takes them.

What was left open there: the strips' sum lay in GPU memory and still had to be copied into the network's buffer, up to 4 MiB a layer.

## Change

- `model/moe.py`, `step_is_prompt_only`: no row of the step belongs to a decode request (`num_decode_tokens` of the attention's metadata, asked once a step). False while a graph is recorded.
- `tilelang/moe.py`, `PROMPT_TALL_ROWS`: on four Sparks such a step of 258 to 409 rows takes the 96-row tiles in strips. Every other step keeps its kernels.
- `tilelang/moe.py`, `moe_combine_strip_v41_roce`: **no copy.** Each strip writes its sums straight into the network's send slot. Where the all-reduce takes two steps (from 52 rows on the ring), a strip is exactly one Spark's block, so it goes on the wire as soon as its strip ends, while the next is computed.
  This Spark's own block, which is not sent, comes last.

No setting and no switch. The scratch of a call covers both ways; at these rows that is at most a few MB more, and longer prompts need far more anyway.

## What it can bring

1.7 to 6.2 ms of a prompt's first token, by calculation: the gains above over layers 0 to 19. Layers 20 to 39 see only a prompt's last 128 rows (`replay_window`). The early sends may add to that. Neither is measured on a ring yet.

## Tests

| Test | What it shows |
|---|---|
| `test_prompt_alone_gives_the_same_bits_in_strips` | the same bits at 257, 258, 384, 409 and 410 rows, with and without the shared expert, with rows routed nowhere; the strips act only from 258 to 409 rows and only for a prompt alone; nothing is written behind the scratch |
| `test_prompt_strips_fill_the_send_slot` | the send slot, the counters and the control words are those of the served kernels, in one and two steps, over two operations; each block rings as its strip ends, this Spark's own last |
| `test_only_four_sparks_take_strips_for_a_prompt_alone` | two and three Sparks are left as they are; the scratch never shrinks with more rows |
| `test_a_step_without_answering_rows_is_a_prompt_alone` | how a step is recognised |

All are in files that `config/release-tests.json` runs. The new kernel is also in the list of the launch-order check (`deepseek_v41_pdl_sources.py`).

## Cluster shapes

| Shape | Acts |
|---|---|
| One and two Sparks | no: their limits go by rows, and the slots of the experts need other kernels |
| Three | no: +0.4 to +5.5% on text from 180 rows, one text -1.3%, and the split starts at 205 rows |
| Four | prompts whose uncached part has 258 to 409 rows, no answering request beside them |
| Six and more | not timed; a strip is a Spark's block only with four |

## To do

1. The unit tests on one node.
2. On the ring: first token of prompts of 260 to 400 uncached tokens against the base, answers byte for byte.
