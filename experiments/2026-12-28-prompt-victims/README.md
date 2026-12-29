# A prompt evicted the experts of the layers it still had to run

- **Date:** 2026-12-29
- **Status:** confirmed. Four boots on dgx1, one of them disturbed, and a pair on the proven branch on dgx4: the first token of prompts of 1,500 to 4,000 tokens comes 13 to 17% sooner, all answers are the same, and copying requests lose nothing.
  See "Results" and "Results of the pair". The merge for candidate-91 is `2fe5b7949ad` (`exp/2026-12-29-prompt-victims-for-candidate-91`), without `5aff3c52cf7`, which has a fault.
- **Change:** `148876b9107`, and `8262b18c686` with two small ones on top (see "After the first commit"), in `expert_slots/cache.py` and one place in `model/model_state.py`; tests in `tests/kernels/moe/test_prompt_victims.py`
- **Base commit:** `840ec68f5be`. The change does not need the pair counts it builds on, but alone it does not apply to candidate-91 r14 without a conflict.
- **One variable:** which experts a step with a prompt's rows evicts, when the prompt has no chunk plan

## Question

On one Spark the first token of a prompt of 1,500 tokens waits for about 6,100 experts from the drive. Such a pass over all layers uses more experts than
there are slots, but it need not read any of them twice. How many of the 6,100 were in memory when the prompt came, and were thrown out before their layer ran?

## Cause

A prompt without a chunk plan chose its victims by a rule that keeps what this pass has used and gives what it has not used yet. In a pass over all layers
that is the wrong way round: the layers to come lose the experts that they are about to use, and the layers behind keep theirs. How much it costs depends on
the scores left by the work before. That is why four copying requests read more with the pair counts by row (`experiments/2026-12-28-pair-counts-by-row`).

## Change

Each expert gets the chance that losing it costs a read, and the least likely goes first:

- **of a layer to come:** that this step's rows use it, from the routes of the recent prompts;
- **of a layer that has run:** that the next 60 rows of the answers do, from how often this step's requests did, each request alike;
- **uses in decode** add to both, 0.002 each when nobody is being answered and 0.8 while others are.

A layer's own experts, the drafter's, and the least number that each layer keeps stay, as before. Free and probationary slots go first, as before.

**Not changed:** chunks with a plan (`prefill_next_use`), steps of more than `prefill_protect_rows` rows without a prompt, such as four requests that copy, and
prompts of up to that many rows, which choose as answers do.

### After the first commit

- **The routes are counted once** (`9286f43aeb3`). A layer with one request's rows went over them twice, 196,608 at 32K rows, while the GPU waited.
- **0.002 instead of 0.012 for a use in decode** (`8262b18c686`). With 10,240 slots the counts of earlier answers outweighed what the prompt itself had used. The replays below
  were made with 0.012; for one Spark 0.002 misses 0.05% more over all groups, and 14% less in the 40 steps after a planned prompt on two Sparks.

## Replays

Two recorded boots of one Spark, 5,640 slots. The replay's prompts read within 1% of what the boots read for the long ones, and, in recording 1, 9 and 17% less for four
short ones together. Missing experts of the first step / of each later step, recording 1; recording 2:

| | without | with | first step | later steps |
| --- | ---: | ---: | ---: | ---: |
| prompts of 1,530 to 1,877 rows | 6,134 / 51.3; 6,130 / 50.0 | 4,682 / 52.3; 4,700 / 51.1 | -23.7%, -23.3% | **+1.9%, +2.2%** |
| one copies a file, 1,397 to 2,111 rows | 5,580 / 206.8; 5,591 / 206.5 | 4,245 / 204.9; 4,249 / 204.4 | -23.9%, -24.0% | -0.9%, -1.0% |
| four copy a file, 3,622 rows | 8,659 / 648.7; 8,646 / 703.0 | 6,644 / 648.7; 6,643 / 702.9 | -23.3%, -23.2% | 0.0%, 0.0% |
| eight short prompts, 177 rows | 4,081 / 234.2; 4,072 / 255.6 | 3,112 / 234.3; 3,099 / 255.8 | -23.7%, -23.9% | 0.0%, +0.1% |
| four, prose | 2,568 / 78.0; 2,567 / 71.8 | 2,062 / 77.9; 2,065 / 71.8 | -19.7%, -19.6% | -0.1%, 0.0% |
| four, prose, after copying | 2,634 / 79.7; 2,649 / 91.0 | 2,546 / 79.8; 2,522 / 91.2 | -3.3%, -4.8% | +0.1%, +0.2% |
| all groups, all missing | 424,921; 425,291 | 410,898; 411,271 | | -3.3%, -3.3% together |

**What went wrong on the way:** protecting the layers to come and choosing among the others by their score alone cost four prose requests after copying 7% more
misses in the later steps, all of it in the first 20. The scores were those of the copied text, so the prompt evicted what it had just read itself. Counting
this prompt's own uses removes it.

### Beside running answers

No recording has a prompt that comes while an answer runs. These are put together from recorded steps.

- **A prompt of 1,397 to 2,111 rows** beside one or four answers misses 19 to 23% fewer, and each of the next ten steps 6 to 13% fewer. Two other forms of the rule were
  worse: with all rows of the step alike instead of each request alike those ten steps miss 4 to 13% more than without the change, and 0.012 per use
  instead of 0.8 gives up most of what they gain.
- **A chunk of 6,600 rows in parts**, which end at layers 2, 5, 8, 11, 14, 17 and 20, with an answer step after each: the prompt misses 4 to 7% fewer, the next 40
  steps 4 to 24% fewer, all together 4 to 9% fewer. The steps between the parts miss from 3% fewer to **10% more**.
- **With what the last answer step used held as well** those steps miss from 5% fewer to 6% more. `exp/2026-12-29-one-eviction-rule` adds that, on top of this change and
  `exp/2026-12-28-hold-last-step`. A replay there, written independently, with two answers beside a prompt of 4,000, 30,000 and 120,000 tokens: 17, 11 and 9% fewer
  misses in all, and 17, 10 and 8% without the hold.

### The last chunk after a plan

With a plan the last chunk finds 280 experts of each of the layers 0 to 19 in memory. Put together again (`runs/chunks.txt`): it misses 4,617 to 4,739 experts instead of 4,786 to 4,971, 4 to
5% fewer, and each of the next ten steps 10 to 11% fewer. By today's rule the replay has 2,480 to 2,670 misses in layers 0 to 19 of such a chunk; a boot with marks counted 2,538 for 4,000 rows
(`experiments/2026-12-28-prompt-gaps/runs/marks-base`), though more of them in layers 12 to 19.

### Does it replace `prefill_next_use`?

No. Both decide in one place now (`_next_use_victims`), but they answer different questions: the plan is for a chunk with more of the prompt to follow,
which runs only layers 0 to 19 and then starts again at layer 0, this change for a pass after which decode follows, and for prompts beside answers.

The plan's way was tried beside answers too (`runs/chunks.txt`: 13,500 rows in two and three chunks, put together). Counting a layer that has run as needed again by the next
chunk changes all misses by -1.1 to +0.3%, and dividing the slots by 20 layers instead of 40 as well by -1.1 to +1.1%. So nothing speaks against the plan's
condition that nobody decodes. **The option itself is not needed for good:** where the plan has been measured it can be the only way. On two Sparks that is `exp/2026-12-28-two-spark-prompt-plan`.

### Two rules for the last chunk on two Sparks

`exp/2026-12-28-two-spark-prompt-plan` (`42804f6b4a7`) has a rule of its own for the last chunk of a planned prompt: layers that are done give up their slots first, those
least used in decode before the others, and while layers 0 to 19 run the drive reads the experts of layers 20 to 39 that decode used most. Simulated with
10,240 slots, 13,500 rows in two chunks (`runs/two-rules.txt`; recording 1, the second one and three chunks agree):

| last chunk | experts waited for | read ahead | misses of each of the next 10 / 40 steps |
| --- | ---: | ---: | ---: |
| candidate-91 r12 | 1,758 | 0 | 68.5 / 58.5 |
| the plan's order | 1,512 | 0 | 83.0 / 79.5 |
| this order | 1,510 | 0 | 63.9 / 58.7 |
| the plan's order, 64 read ahead after each layer | 994 | 1,280 | 89.6 / 86.5 |
| this order, 64 read ahead after each layer | 964 | 1,280 | 58.1 / 59.7 |

**So one rule is enough: this order, together with the plan's reading ahead.** For the first token the two orders are equal, but the answer after the plan's order
misses a third more: it evicts what the prompt used in layers 0 to 19, and the answer uses that next. Reading ahead is worth a further 36% of the waits. Its choice by use in decode is better
than one by what the last prompts used (964 against 1,052 waits). When the two are joined, `_prompt_order` has to be given the layer that runs, not the one that is read for:
the layers between them have not run yet.

## Cluster shapes

- **Acts on:** one and two Sparks, the shapes with expert slots. It needs neither `pair_eviction` nor `prefill_next_use`. Three and four Sparks hold all experts in
  memory; nothing changes there.
- **Measured on:** one Spark, four boots, see "Results". For two Sparks a simulation, `runs/two-sparks.txt`: the routes recorded on one, with 10,240 slots, no pair counts and
  `prefill_protect_rows` 64. Missing experts of the first step / each later step, recording 1; the second one differs by at most 2% in the first step:

| two Sparks, simulated | without | with | first step |
| --- | ---: | ---: | ---: |
| prompts of 1,530 to 1,877 rows | 2,781 / 11.9 | 1,990 / 10.0 | -28% |
| one copies a file | 1,943 / 29.5 | 1,500 / 30.2 | -23% |
| four copy a file, 3,622 rows | 4,833 / 79.4 | 2,548 / 76.9 | -47% |
| four asks at once | 5,214 / 25.0 | 3,560 / 25.6 | -32% |
| eight short prompts | 874 / 40.3 | 742 / 40.3 | -15% |
| all groups, all missing | 106,402 | 97,918 | -8.0% together |

- **To test on one Spark:** the first token of prompts of 1,500 to 4,000 tokens, and prompts beside running answers with the decode speed of those answers. Without, with, with,
  without on one node; the same answers at temperature 0.
- **To test on two Sparks:** the same, on one pair of nodes. Without the prompt plan this order also decides in all chunks of a long prompt, so also prompts of
  30,000 to 120,000 tokens. With the plan, this order replaces the plan's own one in the last chunk
  and keeps its reading ahead, see above. The two are not joined in code yet.
- **On three and four Sparks:** nothing to test.

## Rule, written before the first boot

One Spark, 5,640 slots, candidate-91 r12's image. Boots without, with, with, without; `without` is `5aff3c52cf7`, `with` holds this change and the two before it
(`exp/2026-12-28-pair-counts-8192-rows`, `exp/2026-12-28-prompt-experts-weight`). `client.py` gives each boot the same 50 requests, about 13 minutes.

- **It has to act:** the drive reads less before the first token of the prompts of 1,500 to 4,000 tokens, in both boots with it than in both without.
- **Keep it** if those first tokens come sooner, alone and beside two running answers, and all answers of single requests are the same.
- **A group that is slower in both boots with it than in both without** does not end it, but its cause has to be found before a merge.
- If it holds, one boot each with only the first and with the first two changes tells the parts.

**Expected, from the replays:** 23 to 24% fewer experts before the first token alone, 19 to 23% beside answers. At 1.3 ms an expert that is about 1.9 s of 7.5 s. Four copies
start 2 to 3 s sooner. The two running answers miss 6 to 13% fewer in the ten steps after such a prompt. Decode of prose and code, one and four at once, about as before.
For 12,000 and 30,000 tokens only the last chunk changes, 4 to 5% fewer.

## The boots on dgx1

**5,600 slots, not 5,640, in all arms.** With 5,640 the memory guard stopped the first boot (`without`, none of the changes in it) at 2.49 GiB available, when the prompt of 4,000 tokens came. The guard's
limit is 2.5 GiB and stayed as it was.

- On dgx1 the output head did not fit into the memory reserved for the display, in each start that was looked at: 1,720 MiB in 5 buffers there, the head in ordinary memory, 9.44 GiB of weights.
- dgx2 holds all three large tables in the display memory, 1,957 MiB in 3 buffers, and 8.93 GiB of weights, with the same code. Yesterday's boots there went down to 3.2 to 3.5 GiB.
- dgx1 is the only node with a screen connected. Whether that takes the room is being looked into elsewhere; it is not shown yet.

40 slots fewer give back 0.66 GiB. **So these boots compare with each other only,** not with boots of 5,640 slots, here or on another node.

Two starts do not count, and are kept:

- `runs/killed-without-1`: the boot with 5,640 slots, 19 of the 50 requests done;
- `runs/compiling-without-1`: the first start with 5,600. The number of slots is part of what a kernel is compiled for, so all 629 kernels were compiled again. After that the start-up guard (3 GiB) stopped
  it at 2.96 GiB while the graphs were captured. The next start found the kernels and had 3.5 GiB available when it was ready.

## Results

One Spark (dgx1), 5,600 slots, 01:01 to 02:02 UTC on 29 December, in the order without-1, with-1, with-2, without-2. `runs/compare.txt` has every table.

**without-2 was disturbed.** From about 01:48:05 to 01:49:45 UTC somebody else scanned a directory of about a million files on this node. It read from the drive all that time, the page cache fell from 3.7 to
1.6 GiB, and 1.2 GiB of file entries stayed. Its answers count, its times do not, also where they look favourable; the lowest free memory of all four boots, 2.50 GiB, was in it. So the
result rests on **one boot without against two with**. (For what it is worth: without-2's first tokens of single requests are within 0.6% of without-1's.)

| First token, s | without-1 | with-1, with-2 | change | read before it, GB |
| --- | ---: | ---: | ---: | ---: |
| one request, 1,500 tokens | 9.31 | 7.75, 7.75 | -17% | -18% |
| 2,000 | 9.46 | 7.83, 7.83 | -17% | -18% |
| 3,000 | 9.39 | 8.06, 8.07 | -14% | -15% |
| 4,000 | 10.42 | 9.05, 9.08 | -13% | -14% |
| 12,000 | 12.81 | 11.38, 11.36 | -11% | -13% |
| 30,000 | 14.87 | 13.74, 13.73 | -8% | -11% |
| 1,500 to 4,000 beside two running answers | 9.88 to 11.79 | 8.23 to 10.46 | -11 to -18% | -12 to -19% |
| four, prose | 4.08 | 3.54, 3.55 | -13% | -15% |
| four, code | 3.51 | 3.17, 3.18 | -9% | -10% |
| four that copy a file | 14.94 | 12.60, 12.61 | -16% | -17% |
| one, prose; code | 1.50; 1.53 | 1.44, 1.45; 1.45, 1.46 | -4%; -5% | -3%; -5.5% |

- **The two running answers** stand still 17 to 19% shorter while such a prompt runs.
- **Decode:** one and four requests, prose and code, -0.7 to +0.9%; copying +2.5%, after copying +2.8%.
- **Slower in both boots with it:** the 64-token answers after prompts of 4,000 tokens (-3.8%) and 12,000 (-5.7%); 3,000 and 30,000 -1.3 and -1.5%. No whole group got slower.
- **Answers:** 48 of 48 the same in every boot; the two running answers are the same as far as they ran.
- **The parts:** not measured. `with` also has `602feeb9b19` and `840ec68f5be`, and no boot has only the first or the first two.

### Why some answers are slower

The drive reads 10 to 11% more during those answers. Replayed (`runs/ahead.txt`): the prompt now gives up experts of layers 0 to 19 that it used in less than 2% of its rows, 580 to 640 of those that the
answer's next 20 steps want instead of 300 to 380. They count as needed if one of the next 60 rows uses them (`ANSWER_ROWS`), nearly all experts of the layers to come count as needed
at 4,000 rows, and so they compete with the ones that are only a little less likely. A shorter look ahead is better for both: see "Parked".

### A fault in both arms

In all four boots the thread that reads experts while the engine is idle ended with `RuntimeError: io_uring_submit failed: File exists`, 5.1 to 5.4 minutes after the client's first answer, always in the pause
after the last prompt of 3,000 tokens.

- **Cause:** `5aff3c52cf7`. It lets that thread land the reads that an answer has left under way, and with them starts the queued ones. The ring is opened with `IORING_SETUP_SINGLE_ISSUER` and takes
  reads only from the thread that made it. `_start_first_fill` says so and opens a ring of its own for that reason; this change did not. Its unit test has no real ring.
- **Effect:** from then on nothing is read in idle times. The groups up to 3,000 tokens ran before it, with idle reads working in both arms, and have the largest gains. The groups after it had none in
  either arm. No answer changed.
- **Done:** `338894b2e36` (`exp/2026-12-29-idle-thread-off-the-ring`) takes `5aff3c52cf7` back; the merge for candidate-91 has the same. The state before it lets 3 of 56 idle times pass without a read.
  `6b3af52e8ad` on that branch writes an error to the log when the thread ends.

## The pair on the proven branch, written before its boots

`pair.sh`, on dgx4 with 5,640 slots: `f56dd19caed` without, `2fe5b7949ad` with. The unit tests of the second passed on dgx1 (`runs/tests-merged/summary.txt`).

- **Expected:** prompts of 1,500 to 3,000 tokens 13 to 17% sooner as here, since idle reads worked for them here too. From 4,000 tokens on idle reads now help both arms, so both read less before the first
  token, and the gain is the same number of seconds or somewhat less: 10 to 13% at 4,000, 8 to 11% at 12,000, 5 to 8% at 30,000. Beside running answers there is no idle time: 11 to 18% as here.
- **It is confirmed** if the first tokens at 1,500 to 4,000 tokens come at least 10% sooner and all answers of single requests are the same. One boot each has no repeat, so a difference in decode below 3% says nothing.
- **It goes back** if an answer differs or a whole group takes more than 3% longer.
- `io_uring_submit failed` must not be in either log.

### Four copying requests, also written before the boots

`2fe5b7949ad` also brings the pair counts by row, and `f56dd19caed` has them not. In their own four boots four copying requests ran 5.2% slower with them (`../2026-12-28-pair-counts-by-row`). The four boots
here had them in both arms and say nothing about it. So the pair runs the same four requests, 900 tokens each, three times a boot in another order each time (`copying-1` to `-3` in `client.py`), and after the
two long boots come two short ones with only these groups, arms the other way round: base, victims, victims, base. That is six groups an arm in two boots. `copies.py` makes the table. All in all about 72 minutes.
If the node is free only after 05:35 UTC, the two short boots are left out, and there are three groups an arm in one boot; "real" then means all three pairs slower and more than 2% in the mean.

- **Is the loss still there? Expected: yes, in some of the groups, 0 to 5% in the mean.** Nothing that made it has changed: the fit of a draft's price is the same code in both arms as in those boots, and the
  recipe's price is the same 0.38. The fit leaves out steps above 1.5 s. When it only sees steps of one size, it falls back to the recipe's price, too high for copied rows, and stays at about 9 drafts a request
  and step instead of going on to 13.5. Steps of about 1.45 s are right at that limit, so which way a group goes hangs on little, and I cannot say it for a single one.
- **Is it the draft price? Expected: yes.** With the same number of drafts the replays (simulated) miss 4% fewer experts with the pair counts.
  - It is the price if the slower groups verified fewer drafts, and groups with nearly the same drafts (0.5 apart at most) are not more than 2% slower.
  - It is the pair counts if groups with nearly the same drafts are more than 2% slower and read more a token.
- **It is real** if the mean of the six groups is more than 2% slower and at least five of the six pairs are.
- **What I would do then.** If it is the price: keep the pair counts, since one copying request gained 14.5% by them and four code requests after copying 6.8%, and bring the fixed price
  (`exp/2026-12-28-fix-draft-price`) with them. Two things stand before that. Its boots have to show that it helps copies: its own simulation gives four copies 1.1% *less* with the price alone and a gain only together
  with `exp/2026-12-28-hold-last-step`. And it does not merge cleanly into the proven branch, there is one conflict in `spec_decode/adaptive_verification.py`. If its boots do not show it, the pair counts go in without
  a change of the price, and the loss with four copies at once is named in the table of the proven branch.
  Settled before the boots: this last is what happens, unless the boots of the draft price, which end earlier, show that the price and `hold-last-step` together remove the loss.
  If it is the pair counts: they stay out for rows of copied text (`exp/2026-12-29-counts-of-copies` is the start of that), and the prompt's order goes in without them if its unit tests and one boot pass so.

### Where in the answer the loss lies, also written before the boots

The four boots on dgx1 gave each prompt an answer of 64 tokens, so they say nothing about the rest of a longer answer. Only a replay says something about that (simulated, two recorded boots, answers of 257 tokens;
prompts of 12,000 and 30,000 rows put together from recorded rows): with this order an answer misses 4 to 5% more experts in its first 100 tokens after 3,000 and 12,000 rows and 1% more after 30,000. The
surplus comes in about the first 20 steps, some 55 tokens, and after 257 tokens 1% or less of it is left. No boot has shown that yet.

The pair shows it in the engine: after 3,000, 12,000 and 30,000 tokens the answers have 256 tokens now, and the client notes when 60 of them had come and what the drive had read by then. It is about a
minute more a boot. `compare.py` gives both parts apart. The speeds of these three sizes over the whole answer no longer compare with the boots on dgx1; the part to the 60th token does.

- **Expected, to the 60th token:** 1 to 6% slower with this order, as on dgx1 (-1.3%, -6.2% and -2.8%).
- **Expected, from the 60th token on:** level within 2%, each size.
- **The replay is wrong about the length** if the second part is more than 2% slower in at least two of the three sizes. Then the loss does not end by itself, and the repair
  (`exp/2026-12-29-prompt-victims-last-step`) has to be judged by whole answers. One boot an arm and two prompts a size: a single size proves nothing.

## Results of the pair

One Spark (dgx4), 5,640 slots, 05:13 to 06:24 UTC on 29 December: base-1, victims-1, then with the copying requests only victims-2, base-2. `runs/pair/compare.txt` and `runs/pair/copies.txt` have every table.

**Confirmed.** Prompts of 1,500 to 4,000 tokens start 16% sooner, all 64 answers of single requests are the same in both long boots, and so are the two running answers over their whole length. No failed submit, no traceback,
and the thread for idle times ran to the end in each boot.

| | first token | read before it | decode |
| --- | ---: | ---: | ---: |
| one request: prose; code | -16.5%; -10.0% | -18%; -10% | +1.8%; 0.0% |
| four at once: prose; code | -16.3%; -7.6% | -18%; -9% | +6.1%; +12.5% |
| 1,500 to 4,000 tokens | -16.0 to -16.7% | -17 to -18% | +3.5 to -3.8% |
| 12,000; 30,000 tokens | -13.4%; -11.9% | -16%; -16% | -0.3%; -1.4% |
| 1,500 to 4,000 beside two running answers | -7.6 to -20.7% | -9 to -22% | +2.9 to +20.1% |
| four that copy, first boots, four groups | -13.6 to -16.2% | -14 to -17% | +2.4, +5.5, +4.7, -1.7% |
| all groups of a long boot, seconds | 1,197 to 1,119, -6.6% | | |

- **Better than expected** at 4,000 tokens and more: 16, 13 and 12% instead of 10 to 13, 8 to 11 and 5 to 8%. On dgx1 idle reads had ended in both arms by then; here they helped both.
- **One prompt did not gain:** the first of 4,000 tokens beside two running answers, +1.8%; the second -17%.
- **Slower:** the 64-token answers after 4,000 tokens, -3.8%, as on dgx1.
- **To the 60th token** of an answer after 3,000, 12,000 and 30,000 tokens: -1.7, -2.7 and -3.1%, as expected (1 to 6%). **From the 60th on:** +2.9, +0.6 and -0.6%, level within 2% or better. So the loss ends by itself, as the replay said.

### Four copying requests

Three short boots' worth of groups in each arm, 900 tokens a request, arms in the order base, victims, victims, base (`runs/pair/copies.txt`):

| | base-1, base-2 | victims-1, victims-2 | mean |
| --- | ---: | ---: | ---: |
| copying-1, tok/s | 25.26, 24.42 | 26.65, 25.53 | +5.0% |
| copying-2 | 28.01, 27.52 | 29.32, 27.99 | +3.2% |
| copying-3 | 30.78, 30.37 | 30.25, 29.89 | -1.7% |
| all six groups | 27.72 | 28.27 | **+2.0%** |
| drafts a request and step | 8.86 | 8.82 | |
| GB a 1,000 tokens | 411 | 399 | -2.8% |
| first token, s | 14.44 | 12.25 | -15.2% |

**The loss of 5.2% is not there,** against what I expected. By the rule above it would be real from a mean of 2% slower and five of six pairs slower; two of six are, both `copying-3`, by 1.6 and 1.7%, and in both the base had one draft
more a request and step (9.60 and 9.71 against 8.60 and 8.66). The three pairs with nearly the same number of drafts are 1.7 to 5.5% faster and read 2 to 5% less a token. **So the pair counts stay in for copied rows, and nothing has to be named as a loss.** The number of
drafts still jumps between about 8.5 and 9.7 from group to group in both arms: that is the price of a draft, not this change.

## Parked

New work waits until the finished work is in the candidate.

Looking 8 rows ahead instead of 60 is no longer parked: `exp/2026-12-29-prompt-victims-last-step`, for one Spark, against the slower start of the answers after long prompts.

| what | where | figure | missing |
| --- | --- | --- | --- |
| the shares of the parts, `halved-1` and `weighted-1` | `602feeb9b19`, `840ec68f5be` | none | one boot each |
| rows of copied text counted apart | `exp/2026-12-29-counts-of-copies`, `144b9460a3f` | simulated: four code requests after copying 7% fewer misses, all after it 3 to 4% | unit tests, boots |
| length of a copy | `exp/2026-12-29-copy-length`, `23ceb0d4cad` | 27 December, 30 against 15: copying 4 to 6% faster, four code requests after it 7 to 11% slower | two hours on a node |
| reads left under way by an answer, landed properly | `exp/2026-12-29-idle-thread-off-the-ring` | 3 of 56 idle times | a repair, and a test with a real ring |

## How to run

`node.sh` does all of it on one dgx node whose hold names prompt-victims, with a checkout, a container and a file for saved conversations of its own; its head says
how to start it. `arm.sh` is one boot, `tests.sh` the unit tests, `compare.py` and, for copying requests, `copies.py` the tables. `pair.sh` runs the pair on the proven branch.

## Files

- `runs/without-1/`, `runs/with-1/`, `runs/with-2/`, `runs/without-2/`, `runs/compare.txt`: the four boots on dgx1
- `runs/pair/`: the pair on dgx4, two long and two short boots
- `runs/idle-thread.txt`: when the thread for idle times ended in each boot; `runs/tests-merged/`: the unit tests of the merge
- `runs/ahead.txt`: the replays of the slower answers
- `runs/killed-without-1/`, `runs/compiling-without-1/`: the two starts that do not count
- `runs/two-sparks.txt`, `runs/chunks.txt`, `runs/two-rules.txt`: the replays named above
- `../2026-12-28-pair-counts-by-row/runs/replays-prompt-victims.txt`: all other replays
