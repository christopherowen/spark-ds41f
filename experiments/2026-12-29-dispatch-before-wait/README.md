# The first half of a layer's experts starts before the host has the routes

- **Date:** 2026-12-29
- **Status:** unit tests passed; no boot has run yet.
- **Branch:** `exp/2026-12-29-dispatch-before-wait`, on `exp/2026-12-29-shared-expert-before-routes` (8b226fd98b3) and `exp/2026-12-29-pair-counts-after-launch` (7e24ce8cc8f, which contains round four)
- **One variable:** when a decode layer's dispatch and its gate/up kernel are launched: after the host has read the routes, or before it waits for them.

## Question

In a decode step the host waits at each layer for the routes, finds out which experts are missing and only then launches the layer's kernels. The GPU has nothing to do in that time. By calculation from recorded steps, not measured:

| | one Spark, one / four requests | two Sparks, one / four requests |
| --- | --- | --- |
| the shared expert before the routes (the branch below this one) | 2.2 to 2.7 / 1.2 ms a step | 1.6 to 2.2 / 1 to 1.5 ms |
| with this change on top | 2.5 to 3.0 / 1.3 ms | 3.5 to 4 / 2 to 2.4 ms |

A step of two Sparks with one request takes 53 ms, so 3.5 to 4 ms are 7%.

## The change

Right behind the routes, before the host waits for them:

1. The host lands the guesses that have arrived.
2. A small kernel copies the layer's table (which expert is in which slot) to `_slots_seen_gpu`, memory that the host reads as well. Then comes the mark that the host waits for.
3. The dispatch and the gate/up kernel are launched for the experts that this copy has, and behind them the shared expert.

The host then splits the routes by **the same copy**, so the kernels and the host always agree on which experts are in memory. No estimate of when the routes come is needed. The table may change meanwhile, in two ways:

- **A guess lands during the wait.** The reader reports it once its bytes are in the slot and its copies are done (`wait_stream(land=True)`), and it goes into the table. If the copy was made after that, it is a hit. If not, it is not read again: it runs with the missing experts, and
  the log counts it as "just too late".
- **A slot is given up for a missing expert.** The dispatch reads only the copy, so it does not see this. The slots of the experts that this layer uses are protected as before.

When nothing is missing, the down kernel runs as today. When something is, the rows of the early half go into the pool's buffer in the order of the routes (`copy_ranked_routes`), and the missing experts follow as today.

Not started early: steps of two rows, which one fused kernel computes (0.3% and 0.5% of the steps in two recordings); steps while the expert slots have lent memory; and steps with reads still open from the step before.

There is no switch. `ways.patch` holds one for the measurement only.

## Rule, written before any run

- Every answer at temperature 0 is the same as today's, in every run. Otherwise it does not go in.
- It stays if a step gets shorter with one request or with four, by whatever amount, and neither gets longer.
- What would show that it is wrong: many guesses "just too late" (then the copy is made too early), or more experts read per step than today.

## Commands

Unit tests, on a node with 64 KiB pages and no engine, from a checkout of this branch, up to 40 minutes:

    bash experiments/2026-12-29-dispatch-before-wait/tests.sh ~/dispatch-before-wait/unit 2300

Boots: one engine with `ways.patch`, in which today's way, the shared expert alone and both take turns:

    python3 experiments/2026-12-29-dispatch-before-wait/ways.py http://127.0.0.1:8000 OUT.json 600 CONTAINER [SSH_TARGET:CONTAINER]

On one Spark `boot.sh DIRECTORY HHMM` does the whole boot, with the recorded answers first.

One run is four prompts one after another and the same four at once, 300 tokens each. Each way has six runs, twice in each place of the order.

## Results

**Unit tests** (`dgx1`, 29 December, 06:58 to 07:07 UTC, r12 image, `26336d968a7`; `results/unit-tests-dgx1.txt`): all passed, 833, and 2 skipped. The small steps bit by bit 22, the reader 32, the rest
of the experts' list 351 and 79, the changed kernels 349. Among the small steps are the two cases that had to be shown: a guess that lands between the launch and the end of the dispatch
kernel, and a slot that is given up for a missing expert in that time.

**Joined with round seven** (`exp/2026-12-29-dispatch-on-round-seven`): this change with rounds four to seven, the slots that leave 3.5 GiB, and the pair counts on round six. That is the form for the
candidate, so the one-Spark boot runs it, with 5,927 slots. `ways.patch` applies to it.

## Cluster shapes

- **Acts on:** one and two Sparks, which keep the experts in slots. Three and four Sparks hold all experts in memory and run none of this code.
- **Measured on:** nothing yet.
- **To test on the others:** nothing on three and four. When this joins the kernels for the ring, the tile count that the second half takes there has to be passed in `_second_half_1bit`, in both calls.
