# Each layer's experts in one memory half, by the choice of the slot

**Status: rule written, nothing timed yet.**

Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10). Shape: `tp1` with 4 KiB pages
(`experiments/2026-12-27-candidate-91/tp1-4k.json`, 5,472 expert slots in GPU memory).

## Where the question comes from

A Spark's memory is two halves of 64 GiB, and the GPU reads memory that lies in one of them 7 to 9% faster than memory that mixes both
(`exp/2026-12-27-page-kind-sort`). On one Spark, free memory sorted by half makes most experts whole in one half, but any expert may be in any
slot, so a layer's experts still come from both halves and decode gains nothing (`exp/2026-12-28-sorted-memory-one-spark`).

The pool chooses the slot, so it could keep the experts of a layer in one half: when a slot is needed, take the best victim that lies in the
layer's half among the 16 best. In a rough replay of recorded answers, 97% of a layer's experts then lie in its half and the missing experts
per step stay the same (59.8 and 59.7).

## Step 1: what it can be worth, without a change to the engine

`gate.sh` prepares free memory as `cluster start` does, then `expert_halves.py` builds the engine's own `GlobalExpertSlotPool` (5,472 slots,
after 11 GiB for the dense weights), finds the half of every slot, reads real experts of the 40 layers into chosen slots with the engine's
reader, and times the engine's own expert kernels over 40 layers in a row. The same experts, routes and inputs lie in several sets of slots:

| arm | slots of a layer's experts |
|---|---|
| `any` | drawn from all slots, as today |
| `mixed 1`, `mixed 2` | drawn from the slots that are whole in one half, whichever half; two draws |
| `same` | W1/W3 and W2 all in one half |
| `cross` | W1/W3 all in one half, W2 all in the other |

A slot has one index for the W1/W3 pool and the W2 pool, and its two parts need not lie in the same half. The choice of a slot cannot repair
slots that are in pieces, so what it can win is `mixed` against `same` or `cross`, not `any`.

Shapes: six rows, as one request with five drafts runs, of which 2, 3 or 4 are live and the others dead; 9, 12 or 15 experts a layer. The recorded
average is 2.95 live rows and 12.4 experts. Two paths: a layer without a missing expert (`decode_w13_1bit`, `decode_w2_1bit`), and a layer with some
(the hits, then two misses, each through the routed kernels, then the combine). W1/W3 and W2 are also timed alone.

Each round draws new experts and slots. Arms alternate in random order within a round. Before each timing the GPU reads 512 MiB of other
memory, so that no weights are in its cache.

```sh
experiments/2026-12-28-layer-experts-in-one-half/gate.sh OUTDIR
```

**Rule, written before the runs.** Go on to step 2 only if a step of 40 layers gets at least 1.3 ms (1%) shorter with `same` or with `cross` than
with `mixed`, at 3 live rows and with the recorded share of layers: 15.3 of 40 without a missing expert, 24.7 with some. The outputs of all arms
must be the same bytes.

## Step 2, only if step 1 passes

The engine finds the half of each slot by itself, without root and without a new setting; the pool prefers victims in the layer's half; a replay
with the real pool shows at most 0.5% more missing experts; then two boots with and two without.
