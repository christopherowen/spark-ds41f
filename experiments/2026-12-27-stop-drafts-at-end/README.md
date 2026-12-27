# Nothing after the end of an answer

**Status: TBD-STATUS**

Base commit: `01a738b523c`, profile `experiments/2026-12-26-vllm-0.36.0-r7/tp1.json`. The runs mount this branch's
`spark_ds41` over the r6 image, which differs from r7 only in that package.

## Hypothesis

A step verifies up to 5, 7 or 15 drafts. When one of them is the token that ends the answer, nothing
at or after it is needed: accepted, the answer is over; refused, everything after it is thrown away.
Those rows still route to experts, and on one Spark most of those are read from the SSD. If the
engine runs them, leaving them out should end an answer sooner with the same tokens.

## Is there anything to save?

`runs/trace.patch` logs every step's rows, which of them were live (not cut by the draft cutoff), the
tokens that came out, the time and the bytes read. `answers.py` asks for 59 answers that end by
themselves: short, medium and long ones, tool calls, thinking, two-turn conversations, four at once.
One boot on sp4 (`runs/trace-1-*`, `trace_report.py`). The trace waits for the GPU after each step.

| One stream, 50 answers | |
| --- | ---: |
| the end token was among the last step's drafts | 47 of 50 |
| live rows from the end token on, last step | 2.18 (0 to 7) |
| steps with a drafted end token that was refused | 30, with 0.37 such rows each |
| live rows of the step **after** the last one | 2.24 (1 to 6) |
| that step's time and reads | 160 ms (up to 355), 1,568 MiB (up to 4,148) |
| any decode step, fitted | 68 ms + 25 ms per live row; 202 MiB + 340 MiB per live row |

So there are two pieces of waste, and the second is the larger one:

1. **The drafts from the end token on.** About two live rows in the last step of nearly every answer:
   55 ms and 740 MiB by the fit.
2. **The step after the end.** The scheduler hands out step N+1 before the tokens of step N are back.
   When step N ends the answer, step N+1 is already under way with that request's rows, and its
   output is dropped: 160 ms and 1.5 GiB. Its answer is already out by then, so what it delays is the
   next request.

A shorter row does cost less although the step's shape is fixed: a row that is marked dead keeps its
place in the dense layers and the attention but routes to no expert, so it reads none.

With four streams (9 answers) a step of 329 ms and 3.6 GiB held 1.0 live row of the request that had
ended.

## Change

- The step-input kernel (`combine_sampled_and_draft_tokens_kernel`) gets each slot's stop tokens. The
  first draft that is one of them is marked dead with all after it, on top of the cutoff of adaptive
  verification. The row before it already says whether the end token comes out, so the request can
  still end in the same step.
- When the request's last token is itself a stop token, the step under way is the one after the end,
  and all its drafts are dead. Its first row still runs (see "Which form to keep").
- A slot's stop tokens are what the scheduler's `check_stop` ends the request on: the end token unless
  `ignore_eos`, and `stop_token_ids`, up to 8. More than 8 only means that the others are not cut.
  A request with `min_tokens` has none, as the device does not know how far it has come. Stop strings
  are matched on the text after the step and cut nothing.

There is no setting. The arms below were chosen per request by a switch that existed only for them.

## Arms and method

| Arm | |
| --- | --- |
| 0 | as it was |
| 1 | the drafts from the end token on are cut |
| 2 | and the step after the end has no live row |
| 3 | arm 2, but that step still runs its first row, the end token's own |

`ab.py` sends 45 prompts that end by themselves, at temperature 0, and every request has its own cache
salt. Two ways:

- **Paired** (boot 1): a prompt under each arm in turn, then the next prompt. A repeat finds the
  prompt's experts still in memory, which makes everything faster and the saving look different.
- **By list** (boots 2 to 4): the whole list under one arm, then under the next. A prompt comes back
  only after all the others. Orders: 0 1 2 2 1 0; 3 2 1 0 0 1 2 3; 1 3 0 2 2 0 3 1.

Boots 2 to 4 decide. `list_report.py` takes each prompt's mean against its mean under arm 0 in the
same boot. The ± is a 95% interval over prompts: the same prompt run again is not a new sample.

## Which form to keep: the rule, written before boot 4 was read

Boots 2 and 3 show arm 2 (no live row in the step after the end) slowing the next turn's first token by
0.096 ± 0.063 s, which is why arm 3 was added. Boot 4 decides, with boots 2 to 4 read together by prompt
(`list_report.py`, also with `--skip-first`):

1. an arm whose next turn's first token is slower than arm 0 by more than its spread is out;
2. of the rest, the one that ends single answers soonest, if it beats arm 1 by more than the spread of
   the difference; otherwise arm 1, which is the smaller change;
3. if arm 1 itself does not beat arm 0 by more than its spread, nothing is kept.

(Commit `4c2182c9be7`. Arm 3 was in fact added while boot 2 ran, from that boot's first half; boot 3
was its first.)
