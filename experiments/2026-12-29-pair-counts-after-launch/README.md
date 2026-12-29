# Count the pairs behind the launch

**State: written, not run.** Unit tests, the timing of the parts and boots are open.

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

## Tests

- `test_the_first_read_leaves_before_the_slots_are_chosen`: the order above, for layers with all, some and none of the experts in memory, and for a prompt step.
- `test_pair_gain_is_the_same_in_c_and_python`: weighing first and counting later leaves the same weights and counts as one call, in C and in Python.

## Timing of the parts

`time_parts.py` runs the package's own code on the CPU with made-up routes, without an engine. Not run yet.

## Cluster shapes

| Shape | Acts | Measured | Left to test |
|---|---|---|---|
| One Spark | yes, pair eviction is on | no | two boots with and two without it |
| Two | only once pair eviction is on there | no | with pair eviction |
| Three and more | no, no slots | - | nothing |
