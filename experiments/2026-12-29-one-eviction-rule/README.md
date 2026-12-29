# One rule for who leaves the slots: prompts, answers, and both at once

**State: written, not compiled and no unit test run yet; replays only, no boot.**

- Branch: `exp/2026-12-29-one-eviction-rule`. It joins two lines of work and adds what is needed where they meet (`7977e573cb9`):
  - answers: the experts of the step before are evicted last (`exp/2026-12-28-hold-last-step`), the newer half of the slots counts only while steps are narrow
    (`exp/2026-12-29-window-by-step-width`);
  - prompts: the experts least likely to be read again go first (`exp/2026-12-28-prompt-victims`, `148876b9107`, with its own record).
- Each of the three keeps its branch and can be judged alone. The weights by rows (`exp/2026-12-29-pair-weights-by-rows`) are not in here; they touch other lines.

## Question

Both changes alter which expert leaves when a layer needs room. Do they fit together, when a prompt is computed while answers run?

## Rule

| Who needs room | How the victims are chosen |
| --- | --- |
| a prompt whose layers are planned ahead (`prefill_next_use`, long and alone) | `_next_use_order`, unchanged |
| any other prompt step | `_prompt_order`: the chance that a layer's expert is needed again. New: the experts of the running answers' latest step count as needed |
| an answer's step | the C function: experts used since this layer ran before go last, then the use counts with the pair weights |
| an answer's step of more than 32 rows (copies) | the prompt branch of the C function, with the same hold |

Two things had to be added:

1. **A prompt step ends the hold.** "Used since this layer ran before" covers, after a prompt's part of 8,192 tokens, everything that the part used: thousands of experts that no answer
   needs. As committed in `c0c41aece75`, the 24 steps after a long prompt beside two answers miss 3% more than in r14. Now the hold starts at the later of the layer's
   last run and the last prompt step.
2. **The answers' latest step is held while a prompt runs.** `_prompt_order` with its small weight for past uses evicts experts that the answer needs again right after the part.
   Its larger weight (0.8, in `148876b9107`) repairs most of that; the set of the answers' last step repairs a little more.

## Replays: long prompts

Built from recorded prompts of 100 rows and more, ten draws, 5,380 slots. Alone in chunks of 32K tokens, beside two answers in chunks of 8K whose parts end after layers 2, 5, 8,
11, 14, 17 and 20 with a decode step after each. Change of all missing experts, prompt and answers and the 24 steps after:

| | 4,000 alone | 30,000 alone | 120,000 alone | 4,000 beside answers | 30,000 beside | 120,000 beside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| the hold as committed, `c0c41aece75` | 0 | 0 | 0 | 0 | +0.8 | +0.3 |
| ended by a prompt step, share 0.25 | 0 | 0 | 0 | -0.8 | -0.3 | -0.1 |
| the same, and the prompts' order with its small weight throughout | -17.1 | -17.9 | -2.3 | -8.7 | -2.4 | -1.3 |
| the same, with the weight 0.8 while answers run | -17.2 | -18.0 | -2.4 | -17.0 | -10.3 | -8.3 |
| **and the answers' latest step held, small weight 0.002 instead of 0.012: this branch** | **-16.5** | **-17.4** | **-2.1** | **-17.1** | **-10.9** | **-9.0** |

The standard error is 0.1 to 0.4 beside answers, 0.6 to 0.9 alone. Missing experts of a decode step between two parts of the prompt, and of each of the 24 steps after it:

| | 4,000 | 30,000 | 120,000 |
| --- | ---: | ---: | ---: |
| r14 | 342 / 247 | 131 / 284 | 129 / 293 |
| prompts' order, small weight | 679 / 269 | 236 / 271 | 238 / 276 |
| prompts' order, weight 0.8 | 145 / 237 | 120 / 247 | 125 / 252 |
| **this branch** | **129 / 238** | **116 / 248** | **121 / 253** |

The smaller weight (`8262b18c686`) costs one Spark half a percent here; it is for two Sparks, where the counts of old answers outweighed the prompt's own (see `2026-12-28-prompt-victims`).
A plan ahead (`prefill_next_use`) already chooses in long prompts that run alone, which is why 120,000 gain little there. `replays.txt` has all rules. These replays used a share of 0.25; 0.3 changes one group of answers by
0.3% (`2026-12-29-window-by-step-width`).

## Replays: answers, and what is still missed

Missing experts a step on one Spark (5,380 slots), against an order that knows every later step ("perfect order"):

| | experts a step uses | missing, r14 + fixed price | the hold | hold + share | perfect order | could be avoided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| one answer | 543 | 50.6 | 50.6 | 50.6 | 29.8 | 41% |
| four | 1,416 | 207.4 | 207.4 | 205.7 | 107.0 | 48% |
| eight | 2,134 | 401.7 | 389.8 | 383.3 | 199.3 | 48% |
| two copies and two answers | 1,755 | 373.6 | 356.6 | 354.6 | 169.9 | 52% |
| four copies | 3,899 | 956.9 | 949.6 | 908.8 | 506.0 | 44% |

Of the perfect order's misses 4 to 27 a step are experts that no step has used before (104 with four copies). The rest is a lack of slots.

**How far ahead would one have to know?** Our order, but with true knowledge of the next steps; missing experts a step:

| steps known | 0 | 1 | 2 | 4 | 8 | 16 | 32 | all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one answer | 50.8 | 50.3 | 49.9 | 49.1 | 47.5 | 44.9 | 40.8 | 29.8 |
| two | 97.2 | 94.8 | 92.6 | 88.7 | 82.4 | 73.3 | 62.2 | 51.7 |
| four | 205.3 | 193.0 | 183.7 | 168.8 | 148.2 | 123.6 | 107.6 | 107.1 |
| eight | 382.2 | 340.1 | 312.4 | 274.2 | 228.0 | 201.4 | 199.6 | 199.3 |
| two copies and two answers | 354.6 | 310.7 | 281.2 | 244.4 | 202.2 | 181.1 | 171.7 | 170.2 |
| four copies | 908.9 | 731.9 | 607.5 | 537.3 | 506.4 | 506.0 | 506.0 | 506.0 |

So for one answer, knowing the next step changes almost nothing in **what to evict** (-1%): half of what can be avoided lies more than 32 steps ahead. There, knowledge of the next step helps
only by **reading ahead**, which hides a read behind the computing of earlier layers instead of avoiding it. From four answers on it is worth both: one step ahead avoids 6 to 19%
of the reads, four steps 18 to 41%. Copies are the easiest case, because their next tokens are known before they are computed.

When was an expert of one answer's step last used? 222 of 543 in the step before, 55 two steps before, 75 three to five, 96 six to twenty, 60 up to a hundred, 31 longer ago, 5 never. The perfect
order misses only from the last three groups.

**Can a better use of the past close part of the gap?** An order fitted offline from five rates of use (half-lives of 2 to 512 steps), the time since the last use, the pair weights and
how common an expert is, on one half of the recorded texts, and judged on the other half:

| missing a step | the engine's rule | fitted for this number of answers |
| --- | ---: | ---: |
| one answer | 51.6 | 51.7 (+0.3 +-0.2%) |
| two | 95.3 | 95.6 (+0.4 +-0.3%) |
| four | 174.9 | 175.8 (+0.5 +-0.1%) |
| eight | 346.4 | 353.9 (+2.2 +-0.2%) |

No gain. What the past says, the use counts with the pair weights already say. More has to come from knowing what comes next.

## What a slot is worth

If the order cannot be better, more slots can. Decode on one Spark with all eviction rules of 29 December, against 5,380 slots for the model's layers (replays):

| | one answer | two | four | eight | two copies and two answers | four copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 slots fewer | -2.5% | -3.8 | -4.8 | -5.4 | -4.8 | -6.7 |
| 100 more | +1.2 | +1.9 | +2.5 | +2.8 | +2.5 | +3.5 |
| 200 more | +2.5 | +3.9 | +5.0 | +5.6 | +5.0 | +7.0 |

It is a straight line in this range. A slot takes 17.8 MB, so **1 GiB freed anywhere and given to slots is worth 0.7% with one answer, 1.5% with four and 2.1% with four copies.**

**The drafter's slots.** It keeps about 260 of the 5,640, of which 192 are its guaranteed 64 a layer, and misses almost nothing: 0.03 of 23 experts a step with one request, 0.6 of 60 with several.
With 192 slots it missed 0.2 and 1.4 (`2026-12-26-drafter-experts`). For the model's layers the last 100 slots avoid 1.2 misses a step with one answer and about 9 with four, so the drafter's last slots are
worth less than the model's. But it skips an expert that is missing, and its drafts get worse: when it waited for those 0.2, a step gave 0.5% more tokens, if that was not chance. By this rough count giving 50 of its
slots to the model brings 0.3% with one answer and 1% at most with four. Two boots cannot show that. It needs the drafter's routes first, which no recording has; not built.

## Steps of more than 32 rows

- **Choosing by the answers' rule instead of the prompts'**: four copies +0.9%, eight copies +0.4%, but copies among eight requests -1.5%, because one mean of the pair weights
  over a step of 40 rows suits nobody. Not in this
  branch. With the weights averaged by rows the loss is gone and the gain stays: `exp/2026-12-29-wide-steps-by-answer-rule`.
- **96 rows and more**: only eight copies reach them (up to 128 rows, half of their steps). Their hold can exceed the room: 18% of the experts evicted there were held ones. It never happened that a layer had only
  held ones to choose from, on average 4,190 of the 5,380 slots were held, and among held ones the use count decides. The result was still 0.7 to 1.3% better than without the hold, and no
  single step was worse. Four copies, 64 rows, never evict a held expert.

## Cluster shapes

| Shape | What acts there | Measured |
| --- | --- | --- |
| one Spark | everything | replays |
| two Sparks | the hold changes nothing in any group with 9,980 slots a node, the share only eight requests that partly copy (-2.1% missing); the prompts' order the most. The two additions of this branch act when a prompt runs beside answers | answers: replays, see `2026-12-29-window-by-step-width`. Prompts: `2026-12-28-prompt-victims`. Both at once: nothing |
| three, four | nothing: all experts are in memory | - |

To test on two Sparks: a prompt of 30,000 tokens beside two running answers, with the answers' step times during the prompt and after it.

## To do

1. On a node: `tests/kernels/moe/test_expert_pool_optimizations.py`, `test_expert_pool_fast_decode.py`, `test_prompt_victims.py`.
2. Two boots of the whole rule against the `held` boots of `2026-12-28-draft-price-boots`, with one group more: two answers, and a prompt of 30,000 tokens that starts while they run. Measured are
   the prompt's first token, and the answers' step times during and in the 24 steps after it.
