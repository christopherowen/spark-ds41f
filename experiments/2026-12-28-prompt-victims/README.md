# A prompt evicted the experts of the layers it still had to run

- **Date:** 2026-12-29
- **Status:** rule, tests and replays (simulations) written. **No engine has run with it, and no result of its unit tests is recorded here.**
- **Change:** `148876b9107`, in `expert_slots/cache.py` and one place in `model/model_state.py`; tests in `tests/kernels/moe/test_prompt_victims.py`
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
- **uses in decode** add to both, 0.012 each when nobody is being answered and 0.8 while others are.

A layer's own experts, the drafter's, and the least number that each layer keeps stay, as before. Free and probationary slots go first, as before.

**Not changed:** chunks with a plan (`prefill_next_use`), steps of more than `prefill_protect_rows` rows without a prompt, such as four requests that copy, and
prompts of up to that many rows, which choose as answers do.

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

## Cluster shapes

- **Acts on:** one and two Sparks, the shapes with expert slots. It needs neither `pair_eviction` nor `prefill_next_use`. Three and four Sparks hold all experts in
  memory; nothing changes there.
- **Measured on:** no shape. Replays for one Spark, above. For two Sparks a simulation, `runs/two-sparks.txt`: the routes recorded on one, with 10,240 slots, no pair counts and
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
  30,000 to 120,000 tokens. With the plan, `exp/2026-12-28-two-spark-prompt-plan` has a rule of its own for the last chunk, in which the layers that are done
  give up their slots first. This change does the same and more, so that part should then go. The two have not been joined or replayed together.
- **On three and four Sparks:** nothing to test.

## Files

- `runs/two-sparks.txt`, `runs/chunks.txt`: the replays named above
- `../2026-12-28-pair-counts-by-row/runs/replays-prompt-victims.txt`: all other replays
