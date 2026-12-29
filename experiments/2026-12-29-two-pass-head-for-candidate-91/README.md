# The head in two halves of 4 bits, for candidate-91

<<<<<<< HEAD
**Not tested, not for a candidate yet.** Its unit tests have not run on this base, and no engine was started with it. What has to happen first is under "Before it goes into a candidate".

- **Base:** first `47ea3ae06b1` (`exp/2026-12-29-proven-next`), now that branch's `09ae09fccde`, merged without a conflict as `02867c9c9e5`. The boots without the head run `09ae09fccde`.
=======
**State: on round five, unit tests and boots open.** What has to happen before it goes into a candidate is at the end.

- **Base:** `306854ebea5`, round five of the proven changes (`exp/2026-12-29-prompt-plan-for-candidate-91`). This branch, `exp/2026-12-29-two-pass-head-on-round-five`, has only the head's own commits. They were written on `47ea3ae06b1` and are kept there as
  `exp/2026-12-29-two-pass-head-for-candidate-91`, which also carries the locked host memory. The files that the change touches are the same on both, because rounds four and five touch none of them.
>>>>>>> c5f3cc340afaa8caa458e7beffb06a77e30fb5bb
- **Record of the measurements:** `exp/2026-12-28-two-pass-head` (`4fb835315f5`), `experiments/2026-12-28-two-pass-head`, with all runs, result files and scripts. They are not copied here: 36,100 lines.
- **One variable:** how one Spark finds the best token of a row. Today it reads an 8-bit copy of the whole head. Here it reads the upper 4 bits of every vocabulary row, then the lower 4 bits of the rows that
  can still win. A second change belongs to it: a step asks for the best token of a row and no longer for the best four.

## What is on the branch

| Commit | What |
|---|---|
<<<<<<< HEAD
| `731ad222926` | The change as tested in `43cc108a1cf`, as one commit on the new base |
| `96e45aeb9f1` | A repair (below) and its test |
=======
| `d8be36a2ec8` (first `731ad222926`) | The change as tested in `43cc108a1cf`, as one commit |
| `664da6df478` (first `96e45aeb9f1`) | A repair (below) and its test |
>>>>>>> c5f3cc340afaa8caa458e7beffb06a77e30fb5bb

One commit and not a merge, because the history of `43cc108a1cf` holds the middle pass (`dc0a229f609`, taken out again by `ade798ecaec`) and the result files. `git merge-base --is-ancestor` therefore does not find
the old commits here; compare the files instead.

Size: 1,130 lines added and 350 removed in the package, 880 of them in the new file `tilelang/vocab_halves.py`, and `tilelang/head_directions.bin` with 1.3 MB.

**Left out:** the middle pass (`exp/2026-12-28-head-middle-pass`, never compiled), the study of wider steps, and the price of drafts that later commits of the old branch carry.

**Left over:** `SinkSampler.alternates_of_greedy_top_candidates` is now used by tests only.

<<<<<<< HEAD
## Conflicts with the new base
=======
## Conflicts when it left the old base
>>>>>>> c5f3cc340afaa8caa458e7beffb06a77e30fb5bb

- `tilelang/vocab.py`, three places: the base took `__restrict__` from parameters that the kernel before may still write; the change gave the same parameters new types. Both are kept.
- `tilelang/vocab_halves.py`, no conflict in Git but a fault: see the repair.
- `worker/packed_bf16.py`, `runner/mixin.py`, `sampling/gpu_sink.py`: merged by Git and read again. The base changed where the head's tables lie and which rows count as collapsed, the change how many candidates are read.
  The two halves together have the size of the 8-bit copy and use its place in the display's reserve, which is still one piece.

## The repair

`vocab_input_norms` adds up products that `vocab_direction_products`, launched just before it, writes. It read them through `const float* __restrict__`. The compiler may turn such a read into one of constant memory and place it before the
kernel waits for the one before; it can then see old values. The norms would come out wrong, a bound could be too small, and the row that wins could be left out. The rule against it (`20e575842d2`) is younger than this change.

- **Seen:** never. 2,048 recorded steps and all answers of the boots were equal.
- **The compiled kernel does not read early**, neither before the repair nor after it: `early-read.sh` on dgx4, 29 December, in the image of r12. The wait stands at the kernel's start (0x10) and no read comes before it. Before the repair the kernel reads `products` as constant memory,
  now only `x_norm`. So the fault was in the source only; another compiler could have placed the read before the wait.
- **Builds that have it:** the recorded one-Spark stack `bc9c20312fd`, `exp/2026-12-28-one-spark-safe-stack`, the one-Spark test builds, and the three arms of `exp/2026-12-29-eviction-boots`. Candidate-91 and the proven
  branch do not have the head.
- **Test:** `test_deepseek_v41_tilelang_constant_reads.py` now runs the greedy, the sampled and the drafter's chain with a head of two halves too, in one pass and in two, and names the kernels it has to see. The session
  check (`deepseek_v41_pdl_sources.py`) knows the six new kernels.

## Why the chosen words stay the same

The first two passes never choose a word. They only decide which vocabulary rows are read in full, and they may leave out a row only if it is certain that it cannot win:

1. Four bits of a weight give a rough score. The true score differs from it by the product of the input and what the four bits leave over. That product is at most the sum, over four parts of the space at right angles to each
   other, of (length of the input in that part) times (length of the rest in that part). So rough score plus this sum is an upper bound of the true score.
2. The lengths are computed rounded upwards, with allowance for the rounding of the products, of the stored directions and of the scores.
3. The comparison value is a score that was computed in full, that of a row picked by its rough score. A row whose bound is below it cannot win. All others go to the next pass, and what is left after it is read in full.
4. The full scores and the choice among them, ties included, come from the same kernels as before. So token and score have the same bits.

The same argument carries today's 8-bit copy; what is new is the smaller first step and the four parts. If a row holds a value that is not finite, its bound is infinite and it is read in full.

**Checked, on the old base:** token and score had the same bits on all 2,048 recorded steps; unit tests build rows right at the bound, equal rows and rows with values outside the packed format; 32 of 32 answers at temperature 0 in
every boot; 64 of 64 further replies whose rows collapse onto the start token.

## The directions are fitted offline

`head_directions.bin` holds 256 directions that split the space into the four parts. They were **fitted offline, once, on recorded inputs of the head**: the model's own answers to twelve short prompts written for this,
four of prose (tides, a short story, the printing press, central banks), four of code (Python, Go, Rust, SQL) and four in other languages (Chinese, German, Japanese, Portuguese). 2,048 steps, greedy and sampled, three
prompts with thinking on; no user's text.

<<<<<<< HEAD
They decide only how early a row is certain, **never which word wins**: point 1 holds for any directions at right angles. Poor directions leave more rows to read. How much that costs was timed with directions fitted on the other two
=======
They cannot change an answer. They decide only how early a row is certain, **never which word wins**: point 1 holds for any directions at right angles. Poor directions leave more rows to read. How much that costs was timed with directions fitted on the other two
>>>>>>> c5f3cc340afaa8caa458e7beffb06a77e30fb5bb
kinds of text ("held out" in the record).

## One candidate a row

A step used to keep the three next best tokens of each row, in case a row had collapsed onto the start token. Since a collapsed row is computed again, nothing reads them. Relaxed acceptance needs four and still gets them.

**This part runs on every shape. On two to four Sparks it brings nothing worth having** (about 0.01 ms a step). It stays the only way there too, because the answers are equal by construction and a second way would only be
more code: each rank sends its best token instead of its best four, the best of all ranks is always among the ranks' first ones, and score and tie rule are the same. The three others went only into a list that no step reads. Steps
that return logprobs take theirs from the full logits, as before.

## Gain

At 5 to 8 rows the head took 1.90 ms instead of 2.96 and the drafter, which reads the same table, about 0.2 ms less: **1.3 of about 142 ms a step, 0.9%, from the GPU's marks in one boot (`one-1`)**. In tokens a second it did
not show. With four candidates a row the two halves alone saved 0.5 ms at 5 to 8 rows and nothing above. On today's faster build nothing was measured.

## Unit tests

```
experiments/2026-12-29-two-pass-head-for-candidate-91/tests.sh OUTDIR IMAGE     # one node, no engine
```

| Part | Files below `packages/spark_ds41/tests` | What it guards |
|---|---|---|
| `rule`, first | `kernels/test_deepseek_v41_tilelang_constant_reads.py` | no early read of what the kernel before writes |
| `head` | `kernels/quantization/test_deepseek_v41_tilelang_head_halves.py`, `…_vocab.py`, `kernels/test_deepseek_v41_tilelang_pdl.py`, with the session check | bounds hold for every row; tokens and scores have the bits of the full head; the drafter on the shared table |
| `one` | `v1/worker/test_gpu_sink.py`, `test_gpu_shard_grammar.py`, `test_gpu_sampler_extensions.py`, `test_dead_rows.py`, `test_display_carveout.py`, `gpu/test_greedy_verification.py`, `test_lite.py` | one candidate a row, relaxed acceptance, the place of the tables |

On the old base (`52820df0c5d`) the tests of the halves and of one candidate a row passed: 210 passed, 3 skipped, 36 subtests.

## Before it goes into a candidate

1. The unit tests above pass on this base.
2. Two boots with and two without it on the same base, one Spark, alternating. It goes in only with a gain in tokens a second beyond the spread within a boot, and with equal answers. If the gain does not show, it stays here with
   its numbers.

## Cluster shapes

| | One Spark | Two | Three and four |
|---|---|---|---|
| Head in two halves | acts | does not act: a rank does not know the best score of the others | does not act, the same reason |
| One candidate a row | acts | acts, about 0.01 ms | acts, about 0.01 ms |
| Measured on | recorded steps, one boot of the final state | nothing | recorded steps on four, from an earlier test |
| To test | the four boots above | the unit tests | the unit tests |
