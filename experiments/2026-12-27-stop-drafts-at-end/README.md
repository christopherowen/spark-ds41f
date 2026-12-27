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

By that rule arm 3 is kept:

- arm 2 is out: next first token +0.095 ± 0.063 s over the three boots;
- arm 3 ends single answers 0.047 ± 0.033 s before arm 1 (boots 3 and 4, 31 prompts; 0.049 ± 0.038
  without each boot's first pass), and the next turn's first token is unchanged (-0.001 ± 0.025).

The margin of arm 3 over arm 1 is thin. The two boots do not agree on it with all passes counted
(+0.082 and -0.177 s), as arm 3 was the first pass of boot 3 and arm 1 of boot 4, and a boot's first
pass is slow. Without first passes both boots favour arm 3 (-0.023 and -0.076 s). Over two turns arm 1
measured lower, inside the noise (arm 3 +0.10 ± 0.25 s). On `tp2` arm 3 reads less than arm 1
(-0.19 ± 0.06 GB an answer) and takes the same time.

Why the end token's row is worth running although its output is dropped: the next turn's prompt holds
that token, and its row in the step after the end is what brings its experts into memory.

## Results on one Spark (`tp1`, sp4)

Boots 2 to 4, against arm 0, seconds (`runs/list-tp1.txt`). Arm 3 ran in boots 3 and 4.

| | arm 0 | arm 1 | arm 2 | **arm 3, kept** |
| --- | ---: | ---: | ---: | ---: |
| single answers (31 prompts), ended | 5.57 | -0.116 ± 0.057 | -0.282 ± 0.075 | **-0.107 ± 0.074** |
| the same without each boot's first pass | 5.54 | -0.120 ± 0.054 | -0.252 ± 0.072 | **-0.160 ± 0.073** |
| short (12) | 1.65 | -0.149 ± 0.093 | -0.304 ± 0.090 | -0.159 ± 0.093 |
| medium (10) | 8.35 | -0.157 ± 0.084 | -0.297 ± 0.156 | -0.061 ± 0.172 |
| tool calls (6) | 8.35 | -0.107 ± 0.092 | -0.364 ± 0.174 | -0.192 ± 0.073 |
| thinking (3) | 6.42 | +0.133 ± 0.588 | +0.016 ± 0.708 | +0.115 ± 0.806 |
| read per single answer, GB | 60.1 | -1.56 ± 0.82 | -3.87 ± 1.00 | -1.72 ± 1.12 |
| two turns (12): next turn's first token | 0.830 | -0.014 ± 0.018 | **+0.095 ± 0.063** | -0.001 ± 0.025 |
| two turns: both answers | 7.13 | -0.318 ± 0.257 | -0.099 ± 0.265 | -0.223 ± 0.307 |
| four at once (2 groups), all ended | 13.6 | -0.59 | -1.04 | -0.23 |

So an answer ends 0.11 to 0.16 s sooner, 2 to 3% over all and about 10% for the short ones. Not
shown by these runs: a gain for thinking answers (3 prompts), for arm 3 on medium answers, on two
turns taken together, or with four at once (2 groups, too few for an interval worth giving).

Boot 1, paired, arms 1 and 2 only (`runs/ab-1-report.txt`): arm 1 -0.212 ± 0.247 s, arm 2
-0.337 ± 0.276 s over 78 runs; its intervals are over runs, not prompts.

The trace again on the final code (`runs/trace-2-*`, `trace_pair.py`), 50 answers with one stream:

| | before | final code | |
| --- | ---: | ---: | ---: |
| last step: live rows | 5.0 | 3.0 | 0 from the end token on, in all 50 |
| last step: ms | 259 | 138 | -121 ± 24, lower in 48 of 50 |
| last step: MiB | 2,857 | 1,140 | -1,717 ± 321 |
| step after the end: live rows | 2.2 | 1.0 | 1 in all 50 |
| step after the end: ms | 160 | 152 | -9 ± 23 |
| step after the end: MiB | 1,568 | 1,481 | -86 ± 341 |

The saving is in the last step. The step after the end still costs about 150 ms: nearly all of it was
the end token's own row, which is kept for the next turn. **That part of the waste is still there.**
It could be had for answers that nobody follows up, but the engine cannot tell which those are.

## Results on two Sparks (`tp2-switched`, sp3 and sp4)

Two boots; each starts with a pass that is not counted (`runs/list-tp2.txt`). Reads are of sp3 alone.

| | arm 0 | arm 1 | **arm 3, kept** |
| --- | ---: | ---: | ---: |
| single answers (31), ended | 1.620 | -0.022 ± 0.012 | **-0.026 ± 0.009** |
| read per single answer, GB | 8.43 | -0.24 ± 0.11 | -0.43 ± 0.13 |
| two turns (12): next turn's first token | 0.219 | +0.005 ± 0.005 | -0.001 ± 0.006 |
| two turns: both answers | 2.355 | -0.048 ± 0.014 | -0.053 ± 0.009 |
| four at once (2), all ended | 3.43 | -0.06 | -0.12 |

Two thirds of the experts are in memory there (10,240 slots for 15,360 experts; `tp1` holds about a
third), so a row costs far less: 1.6% per answer, about 6% for the short ones.

Three and four Sparks were **not measured**. Their shapes keep every expert in memory, so there is
nothing to read and only the routed work of a few rows to save. The code path is the same for them:
steps that had no draft cutoff now also launch the dead-row form of the input kernel. Measure `tp4`
before this goes into a build for it.

## What must not change

- **Answers.** Every prompt gave one and the same answer in every arm, pass and boot: 49 on `tp1`
  (22 passes by list and the paired boot) and 45 on `tp2` (14 passes), alone and four at once. All 61
  answers of the traced run are the same with the final code as before the change.
- **`ignore_eos`, `min_tokens`, one, three and twelve stop ids, stop strings, sampled answers with a
  seed, and four of these side by side** (`traps.py`): 11 cases, token for token the same as arm 0, on
  `tp1` with the final code (`traps_same.py`) and on `tp2` with arm 3.
- **Follow-up turns.** The next turn does start from other rows than before. An accepted end token
  used to have its row run, so the saved end could include it. Now it never does, and as saved ends
  lie on even places, a turn after an answer that ends on an even place finds 2 tokens less in the
  cache (10 of 18 ends in `traps.py`; two just before a block's edge find 2 more). The time does not
  show it (tables above).
- **Can the next turn's answer change? Yes, now and then, but not by the cut.** After those 18 ends the
  next answer differed from arm 0's in 2 on `tp1` and 3 on `tp2`. In every one the cached count
  differed too. `cache_place.py` asks the same next turn after a first answer that was stopped by
  `max_tokens` just before its end token, so that no end token was ever involved: whenever two runs
  found the same number of cached tokens they gave the same answer, whatever the arm (`tp2`, arms 0, 1
  and 3, `runs/cache-place-tp2.txt`; `tp1`, final code, `runs/cache-place-tp1.txt`). The question is a
  near tie, and the answer depended on where the cache ends before this change as well: arm 0's
  differs from the answer without a cache at some of the ends.

## Tests

In the r6 image with the final code mounted (4 KiB kernel):

- new: `test_dead_rows.py` (the cut, the lower of two cuts, the step after the end, the tokens
  committed), `test_saved_ends.py` (the next turn needs nothing of the last token's row),
  `test_adaptive_verification.py` (what counts as a stop token against the scheduler's `check_stop`,
  a slot's reuse, steps without a cutoff). 34 pass in the first two files.
- `runs/mutants.txt`: five deliberate breakages of the change, each caught by the new tests.
- the drafting, rejection, kernel-preparation and step-input files: 1,747 pass, 2 skipped.
TBD-TESTS
