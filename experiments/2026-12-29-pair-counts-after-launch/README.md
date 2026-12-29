# Count the pairs behind the launch

**State: joined with round six (`exp/2026-12-29-pair-counts-on-round-six`), unit tests passed, parts timed. Open: two boots with it and two without on one Spark (`exp/2026-12-29-pair-count-boots`).**

With `pair_eviction`, a layer weighs its experts by how often they ran together with the step's experts, and then counts the step's rows into the table from which the next step's weights come. Both happened between the layer's
routes and its reads and kernels. Only the weights are needed there. So the counting now runs when the layer's first read and first kernels are under way, together with the other counts that wait for that (`count_routes`).

- **Base commit:** `0201bfbb1b5` (`exp/2026-12-29-round-four`).
- **The one change:** when `update_pair_gain` counts, and, in a layer without a missing expert, also when it weighs. No setting.
- **Answers and choices:** the same bit for bit. The weights are made from the same counts as before, because a layer's table is its own and the layer is weighed again only in the next step.

## Why

Two Sparks ran the same steps with and without pair eviction on 29 December (`2026-12-29-two-spark-window`). The pool's own times, ms a step with one request, steps 513 to 768 of the boots:

| | without | with |
|---|---:|---:|
| Host work between routes and launch | 10.6 | 11.4 |
| Waiting for the drive | 5.8 | 4.9 |
| Waiting for the GPU's routes | 28.5 | 28.3 |

Host work took back what the drive gave. The step got 0.3 ms longer although it missed 0.7 experts fewer.

## What runs when

| Layer of | Before | Now |
|---|---|---|
| A decode step with a missing expert | first read, weigh and count, choose slots, kernels | first read, weigh, choose slots, first kernels, count |
| A decode step without one | weigh and count, kernels | kernels, weigh and count |
| A prompt step | count up to 256 rows a request, choose slots, reads, kernels | choose slots, reads, kernels, count |

**What keeps the counts apart from their readers:** the thread that serves the layers does all of it, one after another. A layer's table (`pair_counts`, `pair_uses`, `pair_past`) is read and written only for that layer. It counts before the thread goes on
to the next layer, and it weighs again only in the next step. The routes are read from the buffer that `count_routes` already reads at that point. In a layer without a missing expert, nothing chooses a slot between the launch and the weighing:
the look-ahead's reads come after it.

The path without the C reader (`_run_resident_first_decode`) weighs and counts in one call as before.

## Joined with the copied text of round six

`8705c124767` (`exp/2026-12-29-rounds-four-to-six`) raises weights for the experts that a copied text will need (`hold_copied_text`). Both changes touch the same lines of `cache.py`, so the merge needs these rules:

- **Weigh, raise, choose slots, count.** The weights are raised once a layer and step, directly after the weighing: before the choice of the slots in a layer with a missing expert, behind the kernels in one without. In the first layer this also raises the weights of all later layers,
  and none of them chooses a slot in between.
- **The later count leaves the weights alone** (`weighed`). In a layer that runs only some rows of several prompts, `update_pair_gain` sets the weights back to 1; called a second time for the count, it would have wiped what the copied text had raised.
- **A prompt step** raises nothing. What it keeps of the copied text stays before its kernels, only the pair count moves behind them.

One bound is new in a decode step with a missing expert: the count takes at most the last 256 rows of a request, as in a prompt step. A request never has more in a decode step (31 with 30 copied drafts), so the counts stay the same.

## Tests

- `test_the_first_read_leaves_before_the_slots_are_chosen`: the order above, for layers with all, some and none of the experts in memory, and for a prompt step.
- `test_pair_gain_is_the_same_in_c_and_python`: weighing first and counting later leaves the same weights and counts as one call, in C and in Python.
- With round six: the first test also checks where the copied text raises the weights, and `test_a_later_count_leaves_raised_weights_alone` that a later count keeps them.

Run on dgx1 on 29 December at `d15a2567887` in the image of r12: `test_expert_pool_optimizations.py`, `test_expert_pool_fast_decode.py`, `test_expert_idle_reads.py` and `test_native_reader_failures.py`, 75 passed, none failed.
Joined with round six, on dgx2 on 29 December at `9a99713388c`, 14 files: 156 passed, none failed.

## Timing of the parts

`time_parts.py` runs the package's own code on the CPU with made-up routes, without an engine. On dgx4, cores 5 to 9 and 15 to 19, 29 December, ms for the 40 layers of a step:

| Requests x rows | Experts a layer | Weigh | Count | Both in one call |
|---|---:|---:|---:|---:|
| 1 x 3 | 16 | 0.31 | 0.23 | 0.36 |
| 1 x 4 | 21 | 0.34 | 0.25 | 0.40 |
| 4 x 3 | 61 | 0.55 | 0.40 | 0.78 |
| 4 x 5 | 91 | 0.68 | 0.48 | 1.03 |
| 8 x 3 | 112 | 0.86 | 0.59 | 1.27 |
| A prompt step of 30 rows | | | 0.70 | |
| A prompt step of 256 rows or more | | | 3.5 to 3.8 | |

- With one request the counting takes 0.23 ms a step, and the weighing in the layers without a missing expert (about three of four) another 0.2 to 0.25. So **about 0.45 ms a step** leaves the time before the launch, not the whole 0.8 ms that the pool's times
  show for pair eviction. The rest must be the choice of slots, which looks up a weight for every slot. It stays where it is.
- A prompt step gets up to 3.5 ms shorter, once for each chunk.
- A second call costs 0.1 to 0.2 ms more in all, behind the launch.
- By calculation 0.4% of a step on one Spark (about 105 ms with one request) and 0.8% on two (53 ms), if the GPU waits for all of it. The boots decide.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | yes, pair eviction is on | no | two boots with and two without it |
| Two | only once pair eviction is on there | no | with pair eviction |
| Three and more | no, no slots | - | nothing |
