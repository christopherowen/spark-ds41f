# Nothing after the end of an answer

**Status: DRAFT**

Base: `01a738b523c`, profile `experiments/2026-12-26-vllm-0.36.0-r7/tp1.json`.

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
| that step's time and reads | 160 ms, 1,568 MiB |
| any decode step | 68 ms + 25 ms per live row; 202 MiB + 341 MiB per live row |

So there are two pieces of waste, and the second is the larger one:

1. **The drafts from the end token on.** About two live rows in the last step of nearly every answer.
2. **The step after the end.** The scheduler hands out step N+1 before the tokens of step N are back.
   When step N ends the answer, step N+1 is already under way with that request's rows, and its
   output is dropped.

The rows do have a price of their own although the step's shape is fixed: a row that is marked dead
keeps its place in the dense layers and the attention but routes to no expert.

## Which form to keep: the rule, written before boot 4 was read

Boots 2 and 3 show arm 2 (no live row in the step after the end) slowing the next turn's first token by
0.096 ± 0.063 s, which is why arm 3 was added. Boot 4 decides, with boots 2 to 4 read together by prompt
(`list_report.py`, also with `--skip-first`):

1. an arm whose next turn's first token is slower than arm 0 by more than its spread is out;
2. of the rest, the one that ends single answers soonest, if it beats arm 1 by more than the spread of
   the difference; otherwise arm 1, which is the smaller change;
3. if arm 1 itself does not beat arm 0 by more than its spread, nothing is kept.
