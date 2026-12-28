# Expert slots laid out by memory half, once, at the start

**Status: a gain in the kernels, none shown in the engine.** The layout works: 87% of W1/W3 lie in one half of the memory instead of 58%, W2 in the other, the dense weights stay where they were.
Alone, the expert kernels of a step get up to 1.3 ms shorter with it. In the engine one request runs at 20.42 tok/s, between 20.17 and 20.46 in the two boots without it, so the rule below is not met.
Most of the 1.3 ms lie in layers that wait for the drive anyway; 0.3 to 0.4% of a step is the estimate of what is left, too little for these boots to show or to rule out. The corrected layout has
one timed boot. The answers are the same bytes. The code is on `exp/2026-12-28-slots-after-dense-weights`.

- Base commit: `3110838d417` (`exp/2026-12-27-candidate-91`, r10) for the kernel timings on `spark-0011`, `tp1` with 4 KiB pages (`tp1-4k.json`, 5,472
  expert slots in GPU memory). `df4128d1feb` (r12), merged into this branch, for the boots, `tp1` with 64 KiB pages (`tp1.json`, 5,640 slots).
- One variable: which physical memory the engine's slot pool puts behind its addresses. No arithmetic, no address of a tensor and no choice
  of a victim changes.

## Where the question comes from

A Spark's memory is two halves of 64 GiB with the border at `0x1080000000`, and the GPU reads memory that lies in one of them 7 to 9% faster than
memory that mixes both (`exp/2026-12-27-page-kind-sort`). `exp/2026-12-28-layer-experts-in-one-half` timed the engine's expert kernels with a
layer's experts in chosen slots: a step of 40 layers was 0.88 to 0.93 ms shorter with W1/W3 in one half and W2 in the other at 3 live rows, 1.1 to
1.2 ms at 4. It was not built, because it wanted to steer which slot an expert gets, at every eviction.

If instead all W1/W3 parts of all slots lie in one half and all W2 parts in the other, every expert of every layer has the good layout, whatever is
evicted. Nothing has to be done while serving.

## Questions

1. Do the sizes allow it? W1/W3 of 5,472 slots are 60.1 GiB, W2 30.1. Free memory after the clean-up of `cluster start`: about 54 GiB in the upper
   half and 52 in the lower in blocks of 2 MiB and more, and about 9 GiB in smaller pieces from both.
2. What is it worth in the engine's kernels, and why was the upper half better than the lower? Candidates: the kernels' other buffers lay in the upper
   half too; the slots of the lower half were made of smaller pages; something else uses the lower half.
3. Can the engine find the half of its memory by itself, without root, in a few seconds at the start?
4. Does the memory come back to the same half after a long prompt had it (`prepare_memory`)?
5. What does it give the engine in decode and in prompts?

## What counts as a gain, written before the first run

- Kernel timing: a layout is better if every round's saving has the same sign.
- Engine: two boots with and two without, in the order without, with, with, without, on one node. A gain counts if both boots with it beat both
  without it. There is no smallest gain. Nothing else may be slower on both boots by more than the two boots without it differ.
- All answers at temperature 0 are the same bytes. Lowest `MemAvailable` is not lower than without it beyond the spread.

## Plan

1. `halves_probe.cu`: plain reads from sets of pieces with known physical addresses. The rate against the share in the upper half, with a little other
   traffic in either half, with small pages; the cost of memory in handles of 2 to 32 MiB; how well timing alone tells the halves.
2. `placed_experts.py`: the engine's expert kernels over 40 layers with W1/W3, W2 and the small buffers each in a chosen half.
3. The layout in `expert_slots/cache.py`, tests, four boots.


## Memory and kernels

All on `spark-0011` (4 KiB pages, driver 580.196.07, kernel 7.0.0-1027, 2,190 MHz, no throttling), 2026-12-28. No engine ran there with the new layout.

### Reads

`halves_probe.cu`, 300 rounds a comparison (`runs/halves-2.txt`; repeated after a reboot in `runs/halves-after-reboot.txt`, same picture).

| Share in the upper half | 0% | 6% | 12.5% | 25% | 50% | 75% | 87.5% | 94% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB/s | 251.2 | 241.7 | 238.0 | 232.9 | 229.4 | 233.2 | 238.2 | 241.8 | 248.5 |

- **A little of the other half costs a lot.** 6% of it already takes 3.8 of the 8.8%. So slots that come back in the wrong half after a prompt, and
  pieces made of both halves, count for more than their share.
- **The upper half is not the faster one.** Plain reads are 1.2% faster in the lower.
- **Small pages cost nothing** as long as they lie in one half.
- **A copy is fastest from one half to the other:** 232 GB/s, 223 within a half, 215 with both mixed.

### The expert kernels

`placed_experts.py`: the engine's own kernels, 40 layers, 15.3 of them without a missing expert, six rounds (`runs/kernels-1`) and five (`runs/kernels-buffers`).
Milliseconds that a step is shorter than with experts from everywhere, which takes 35.0 ms without a miss at 3 live rows. The outputs were the same bytes in every arm.

| W1/W3 | W2 | the small buffers | 2 rows | 3 rows | 4 rows |
| --- | --- | --- | ---: | ---: | ---: |
| upper | lower | all upper | 0.68 | 0.95 | 1.19 |
| upper | lower | all lower | 0.58 | 0.86 to 0.97 | 1.12 |
| **upper** | **lower** | **each scale code beside its tiles** | | **1.29 to 1.36** | |
| lower | upper | all lower | 0.75 | 1.02 to 1.05 | 1.29 |
| lower | upper | each scale code beside its tiles | | 1.23 to 1.25 | |
| lower | lower | all lower (does not fit: 90 GiB) | 1.10 | 1.50 | 1.87 |

- **Why the upper half looked better before:** it was not the half but the scale codes. A kernel reads them together with the tiles, and they lay in the upper
  half. With W1/W3's codes beside the W1/W3 tiles a step is 0.35 ms shorter, with W2's codes in the wrong half 0.3 ms longer. Inputs, workspace and outputs do not matter.
- Why everything in the lower half beats everything in the upper by 0.5 ms is only partly explained: the lower half's 1.2% are about 0.4 ms.

### The forecast for an engine step

1.3 ms at 3 live rows if every slot lies right, in a step of 114 to 134 ms: about 1%. This forecast was wrong, see "Where the forecast went".

### Telling the halves without root

Two pieces of 2 MiB that are read at the same time take 7 to 8% longer if they lie in different halves. Checked against physical addresses: 87 to 90% of the
pieces right after one pass over all memory, 99.2% (98.4 to 99.3) after four, 99.9% after eight; a pass takes 0.9 s for 96 GiB. A first version read each piece in two
pairs in a row and was right for 48%, no better than chance: the second read came from the L2.

### Handles

`runs/handle-cost.txt`, memory gone for 80 GiB: 82.5 GiB in handles of 2 MiB, 81.6 at 32, 81.15 at 64, 81.1 at 1 GiB. Stretches of 64 MiB lay in one half for 88 to 89% of the memory
before the reboot and 99.5% after it. So the pool takes its memory in pieces of 64 MiB.

### One failure

The first kernel timing took the slots' memory twice, its own and the pool's, used up the node's memory, and `spark-0011` rebooted at 18:44 UTC. `kernels.sh` now ends
the container before that (see "Keeping the node up"). The memory after a reboot is much less fragmented: runs before and after it are not one series.

## The layout as built

When the slot pool allocates its memory, after the dense weights have theirs, it takes the node's free memory but for 8 GiB in pieces of 64 MiB, tells their halves by timing
(`expert_slots/halves.py`), keeps W1/W3's tiles and codes from the half that has more, W2's from the other, and frees the rest. Pieces of both halves are the first to go. That takes 4.2 s at every
start. The last 526 slots, whose memory long prompts borrow, are not sorted. Pools under 8 GiB and memory without two halves are left as they were.

The first version (`c68be536`) took the memory before the dense weights and sorted the last slots too, each time they came back after a long prompt. Both cost more than they gave, see "In the engine".

### Unit tests

On `dgx2` in the r12 image (`runs/dgx2/unit-*.txt`). The 13 tests of `test_memory_halves.py` pass (`unit-3.txt`). The first run (`unit-1.txt`) failed two of them, and both were
faults of the tests: they read free memory, and this driver keeps a few hundred MiB of what is unmapped. They now count handles. The second run (`unit-2.txt`) found a fault of
the code: the last slots came back with a part in the wrong half, because their few pieces happened to lie in one half. The first version then took more until it had enough of each; the
corrected one does not sort them. The trimmed code (`unit-4.txt`): its 11 tests pass.

Three tests of `test_prompt_memory.py` fail on `dgx2`, and fail the same way with r12's own code. They read free memory too. The first run took all
of `unit.sh`'s tests: 86 passed, 5 failed, 1 was skipped.

## Nodes with 64 KiB pages

The boots run on `dgx2` (driver 580.196.07, kernel 7.0.0-1027-nvidia-64k). Free memory there after the clean-up of `cluster start`: 53.5 GiB in the lower half, 61.1 in the upper,
all in blocks of 2 MiB. The border is the same, `0x1080000000`. GiB for 5,640 slots, tiles only (codes add about 0.7):

| | always mapped, 5,114 slots | last 526 slots |
| --- | ---: | ---: |
| W1/W3, upper half | 56.2 | 5.8 |
| W2, lower half | 28.1 | 2.9 |

The first column fits. With the last slots W1/W3 needs 62 of the upper half's 61 GiB, less what the system uses, so some of them can have W1/W3 in the wrong half.

Checked against physical addresses before anything else (`runs/dgx2-halves.txt`): the timing is right for 99.96% of 49,142 pieces after eight passes, 99.3% after four. Stretches of 64 MiB
lie in one half for 99.3% of the memory. 1,536 handles of 64 MiB take 2.6 s to make and cost 0.9% more memory than they hold.

## In the engine

`dgx2`, 2026-12-28, 20:06 to 21:09 UTC, one node, candidate-91 r12's image and profile with 64 KiB pages (5,640 slots), 16 GiB for saved conversations. `runs/dgx2/`.

| boot | code | drive before it, GB/s | what |
| --- | --- | --- | --- |
| `base-1-disk-full` | r12 | | no timing, see "Keeping the node up" |
| `base-2` | r12 | 12.3, 12.5 | without |
| `change-1` | `c68be536` | 12.4, 10.1 | first version: the slots take their memory before the dense weights, and the last slots are sorted after every long prompt |
| `look-base`, `look-change` | r12, `c68be536` | | untimed: where everything lies (`look.py`). A first try of both failed in the script and gave nothing |
| `after-dense-1` | `42fd79d1e61` | 12.4, 12.5, 12.6 | corrected: the dense weights first, then the slots; the last slots as they come |
| `base-3` | r12 | 12.5, 12.4, 10.0 | without |
| `look-after-dense` | `42fd79d1e61` | | untimed |

This is not the order planned (without, with, with, without). The first version gave nothing, so its second boot was left out for the corrected one. **The corrected version has one boot.**

Tokens per second after the first token, and seconds to the first token:

| | `base-2` | `base-3` | `change-1` | `after-dense-1` |
| --- | ---: | ---: | ---: | ---: |
| one request, 16 answers | 20.17 | 20.46 | 20.13 | 20.42 |
| - prose | 18.32 | 18.61 | 18.30 | 18.57 |
| - code | 22.44 | 22.72 | 22.37 | 22.68 |
| four requests | 28.63 | 28.83 | 28.63 | 28.69 |
| 64 tokens after a prompt of 30,000 | 17.15 | 17.27 | 16.23 | 17.21 |
| first token, short prompts | 1.657 | 1.662 | 1.674 | 1.652 |
| first token, 400 to 3,500 tokens | 7.628 | 7.616 | 7.615 | 7.622 |
| first token, 30,000 tokens | 13.68 | 13.63 | 13.68 | 13.65 |
| ms a step, one request | 160.5 | 158.5 | 160.8 | 158.8 |
| lowest free memory, GiB (looked at every 10 ms) | 3.37 | 3.49 | 2.89 | 3.19 |

Time for the same answer with one request, in pairs, ± is the standard error over 16 answers:

| | against `base-2` | against `base-3` | against both |
| --- | ---: | ---: | ---: |
| `base-3` | -1.39% ± 0.30 | | |
| `change-1` | +0.23% ± 0.33 | | +0.92% ± 0.24 |
| `after-dense-1` | -1.17% ± 0.39 | +0.21% ± 0.16 | -0.49% ± 0.26 |

- **No gain by the rule above:** the corrected version beats one of the two boots without it, not both. The two differ by 1.4% between themselves. Against both together it takes 0.49% ± 0.26 less
  time, but that error counts only the spread between answers, not between boots. The second boot that the rule asks for was not made.
- `base-3` was the fastest boot although one of the drive readings before it was low.
- **The first version was slower after a long prompt**, 5 to 6% over 64 tokens: sorting the last slots took 0.4 s each time and found 1.6 GiB of the right half for 5.8 wanted. The corrected
  version does not have this loss.
- What it costs: 4.2 s at every start, 0.2 to 0.3 GiB less memory at the lowest point, and 364 lines of code more.

All 44 answers are the same bytes in the four timed boots.

### Where everything lies

`look.py` times every piece of memory in the running engine. Share of the memory that lies in the half where most of the W1/W3 tiles are, and for the dense weights the share in their own better half:

| | without | first version | corrected |
| --- | ---: | ---: | ---: |
| W1/W3 tiles, 56.2 GiB | 58% | 86% | 87% |
| W2 tiles, 28.1 GiB (the other half) | 65% | 100% | 100% |
| attention and shared-expert weights, 6.7 GiB | 98% | 61% | 98% |
| all dense weights and the KV cache, 11.5 GiB | 97% | 71% | 97% |

- **Without the change nearly every expert is whole in one half already.** `cluster start` puts free memory in order since r6, and 99% of the slots have W1/W3 in one half and W2 in one half. What is missing is
  that all experts of a layer lie in the same half.
- **The first version moved the loss instead of removing it.** The slots took their memory first and the attention and shared-expert weights got the rest, from both halves.
- `look.py` cuts the slots' memory into 5,640 equal stretches, but 5,114 slots lie in it, so its stretches are 10% shorter than an expert. The shares by memory are exact, the count of
  whole experts is close.

### Where the forecast went

The kernels alone promised 1.3 ms a step.

- **0.5 ms of it lie in the 15.3 layers without a missing expert, 0.9 ms in the 24.7 with one.** There the GPU waits for the drive after the experts that are in memory: in the trace of
  `exp/2026-12-28-one-spark-step-time` only 4.2 of 22.5 such layers never waited. A kernel that ends sooner then only waits longer.
- The upper half has 47 GiB for the 56.7 GiB of W1/W3, so one expert in seven has them in the other.
- That leaves 0.5 to 0.6 ms of a step of 160 ms: 0.3 to 0.4% is the estimate of what the layout is worth on one Spark, not a measurement. Boots that differ by 1.4% cannot show it.
- `exp/2026-12-28-sorted-memory-one-spark` had found the same from the other side: free memory in order or shuffled changes decode by 0.06% ± 0.16% on one Spark.

## Not covered

- The dense weights, the output head and the KV cache need nothing: they already lie in one half for 97%, and the trace read the attention weights at 93 to 97% of the memory's rate.
- Prompts: the first token does not change. Nothing was tried for them in particular.
- **The loss of 0.7 to 0.8% in prompts with sorted memory on three Sparks is not explained.** In every read and copy timed here, memory in order was faster than mixed, so the loss does not come from
  the rate of plain reads. One thing to look at there is the order of allocation: what is allocated first gets one half whole and what comes last gets the rest, as the dense weights did here.
- 4 KiB pages: kernels only, no engine.

## What would reopen it

- A build in which most layers no longer wait for the drive: then the 0.9 ms count too.
- Several more pairs of boots, if a gain of 0.3 to 0.4% is wanted for 4 s of start time.

`exp/2026-12-28-one-spark-gains-slot-halves` has the change merged onto that day's one-Spark set (`22cf6915478`),
without a conflict and not booted. All slots there are still allocated in one call after the dense weights, by reading the code. To measure it, on a node with r12's image whose hold names HOLDER:

```bash
git clone --depth 1 -b exp/2026-12-28-one-spark-gains-slot-halves https://github.com/christopherowen/spark-ds41f ~/projects/slots-in-the-fast-half && cd ~/projects/slots-in-the-fast-half
B=22cf69154788f41da61796713d2608bd57166cac
QUICK=1 experiments/2026-12-28-slots-in-the-fast-half/turn.sh ~/fast-half-runs HOLDER set-1=$B halves-1=HEAD halves-2=HEAD set-2=$B
```

About 11 minutes a boot and one or two more for the first of each version, which compiles its kernels. `turn.sh` has not run as a whole; its steps have, one by one. Given the 1.4% above, two pairs are the least.


## Keeping the node up

GPU memory took `spark-0011` down under a container limit of 114 GiB, so a limit alone does not protect a node. Every script now has several guards:

- **`guard.py`** starts a command only if the node can give what it takes and keep a floor (10 GiB for the timings, 6 for the tests), looks at `MemAvailable` every
  10 ms, and kills it below the floor. Its own memory is locked.
- **A hard limit of 40 GiB without swap** on every container, the engine's too (`docker update` as soon as it runs). The engine's need is an estimate; a boot shows whether it is enough.
- **The engine** is watched by `guard.py` as well, with a floor of 2.5 GiB, beside its own guard (3 GiB every 0.25 s at the start, 2 GiB every 2 s later).
- **The new code** looks at `MemAvailable` before every 64 MiB. While it chooses at the start it leaves the node 8 GiB, and with less than 7.5 GiB it ends the start with an
  error.
- **`turn.sh` and `arm.sh`** start nothing while a container runs, never replace an engine, and `turn.sh` runs only under the exact holder it was given.

What they cannot stop: one single large allocation, once it has begun.

**The disk needs a guard too.** The first boot on `dgx2` (`runs/dgx2/base-1-disk-full`) filled its disk for about two minutes. An engine reserves 128 GiB for saved conversations on one Spark
(`kv_offload.capacity_gb`), and its first start on a node writes 196 GiB of packed Engram rows; 180 GiB were free. That boot has no usable timing. The engine was stopped and the
file deleted. `engine.json` now reserves 16 GiB in every boot, and `arm.sh` starts nothing with 80 GiB or less free, or 276 if the Engram rows are still to be written.

## Commands

```bash
E=experiments/2026-12-28-slots-in-the-fast-half
$E/halves.sh OUT.txt 96 2                      # reads by half; SORT_ONLY=1: telling the halves; COST_ONLY=1 with several sizes: handles
EXPERTS=DIR $E/kernels.sh OUTDIR               # the expert kernels, all layouts
EXPERTS=DIR LIVE=3 ROUNDS=5 ARMS=mixed/LLLLL,UL/LLLLL,UL/ULLLL,UL/LULLL,UL/LLULL,UL/LLLUL,UL/LLLLU,UL/LUULL,UL/UUULL,UL/UUUUU,LU/LLLLL,LU/LLLUL,LU/LLLUU $E/kernels.sh OUTDIR
$E/halves.sh OUT.txt 96 64                     # with SORT_ONLY=1, on dgx2: the check with 64 KiB pages
$E/setup.sh; $E/unit.sh OUT.txt [TESTS]        # the unit tests
$E/arm.sh base-2 df4128d1feb straight,four,mid,long OUTDIR          # then change-1 c68be536, after-dense-1 42fd79d1e61, base-3 df4128d1feb
$E/arm.sh look-base df4128d1feb none OUTDIR                         # look-change c68be536 none, look-after-dense 42fd79d1e61 nothing
python3 $E/compare.py $E/runs/dgx2 base-2 base-3 change-1 after-dense-1; python3 $E/pairs.py base-2,base-3 change-1 after-dense-1
```
