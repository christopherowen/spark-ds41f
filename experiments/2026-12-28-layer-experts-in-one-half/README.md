# Each layer's experts in one memory half, by the choice of the slot

**Result: not worth building. With every layer's experts in one half, a step of 40 layers gets 0.5 to 0.9 ms shorter; the rule asks for 1.3 ms.
Step 2 was not started, and the engine is unchanged.**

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

## Results of step 1

Three runs on spark-0015 on 2026-12-28 between 15:05 and 15:34 UTC, image `spark-ds41f:exp-candidate-91-r6` with this branch's `spark_ds41`, GPU at
2,177 to 2,184 MHz. Milliseconds for 40 layers at 3 live rows and 12 experts a layer; savings against `mixed`, ± is the 95% interval over six rounds.
Everything is in `runs/`.

| run | `any` | `mixed` | `same` | `cross` | a step saves with `same` | with `cross` | outputs that differ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, no miss / misses | 35.16 / 35.92 | 34.92 / 35.70 | 34.42 / 35.16 | 34.01 / 34.75 | 0.52 ± 0.01 | 0.93 ± 0.02 | 18, see below |
| 2, no miss / misses | 35.12 / 35.92 | 34.90 / 35.70 | 34.39 / 35.15 | 34.00 / 34.75 | 0.53 ± 0.03 | 0.93 ± 0.02 | 25, see below |
| 3, no miss / misses | 35.18 / 35.93 | 34.96 / 35.70 | 34.43 / 35.16 | 34.12 / 34.79 | 0.54 ± 0.02 | 0.88 ± 0.02 | 0 |

With 2 live rows a step saves 0.39 and 0.67 to 0.69 ms, with 4 live rows 0.66 to 0.68 and 1.10 to 1.20 ms. No shape reaches 1.3 ms.

- **There is little left to win.** With slots drawn from both halves the kernels already read their experts at 243 GB/s, and at 250 GB/s with `cross`.
  The memory test on the same node reads 228 GB/s from both halves and 247 from one (8 warps, spread), 8% apart.
- **`cross` is not better because the pools lie apart.** Timed alone, W1/W3 already saves 0.8 to 0.9 ms with `cross` and 0.4 to 0.5 with `same`, and it reads
  no W2. What differs is its half: the lower one for all layers of `same`, the upper one for 36 or 37 of 40 layers of `cross`. Why the upper half is
  faster here is not known. An engine has to use both, so about 0.7 ms (0.5% of a step of 136 ms) is the most to expect.
- **W2 gains almost nothing**: 0.04 to 0.14 ms.
- The slots here: W1/W3 in the lower and W2 in the upper half 1,336 to 1,344, the other way round 1,833 to 1,859, both lower 937 to 962, both upper 20 to 50,
  in pieces 761 to 786. Slots in pieces cost 0.2 ms a step (`any` against `mixed`), and no choice of slot repairs them.

### The outputs that differed

Runs 1 and 2 broke the rule's second condition, in changing arms and only in the path without a miss. The cause was the timing script. To time W2 alone it
left the W1/W3 kernel out, so that `decode_w2_1bit` followed the dispatch directly. That kernel reads its tiles before it waits for the kernel in front of
it, which is safe behind W1/W3 and not behind the dispatch, and it then left its counters of finished routes (`_decode_done_cnt`) wrong for all later calls.

- `check1` and `check2`: the slots hold the same bytes in all arms, and none of 5,760 sweeps of `check2` differs, with a cold or a warm cache, waiting after each layer or not.
- `check3`: 20 sweeps of W2 straight after the dispatch leave 88 counters over. (Stopped after that, by hand.)
- Run 3 has a plain kernel in W1/W3's place and checks the counters: no output differs, and the savings are the same.

The engine always runs W1/W3 between the two, so it is not affected. Anyone who puts `decode_w2_1bit` behind another kernel has to know this.

### Not covered

The copies of missing experts, which run beside these kernels in the engine; one-row and two-row calls (`decode_w13_1bit_m1`, `decode_mega_1bit`); prompts.

## Step 2, not started

The plan was: the engine finds the half of each slot by itself, without root and without a new setting; the pool prefers victims in the layer's half; a
replay with the real pool shows at most 0.5% more missing experts; then two boots with and two without.
