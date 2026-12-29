# The first engines of the proven changes: what stopped the first build, what the second one shows

- **Date:** 2026-12-29
- **Node:** dgx1, one Spark with 64 KiB pages (7.0.0-1027-nvidia-64k), **with a screen connected**
- **Image:** `spark-ds41f:exp-candidate-91-r12` with the checkout's `spark_ds41` mounted, 5,640 expert slots, KV 2,751,463,424 bytes
- **Script:** `experiments/2026-12-29-proven-for-candidate-91/first-boot.sh`
- **Status:** done. The first build did not start on this node, and the cause is known. **The second build starts and gives all 46 recorded answers**; its next turns and the conversations from the drive are right.
  Prompts start sooner. One request alone answers 1.2 to 1.8% slower than the recorded stack, and 4.6% slower after prompts of 41,000 tokens and more; see "What got slower, and why"

| Build | Commit | What it is |
| --- | --- | --- |
| first | `33c4fb8b685` | the proven changes on candidate-91 r16 (package of `f56dd19caed`) |
| second | `cf5b716ca9b` | the first one, with `3a95a3b2cfe`, `3651ab80de7`, the start's free memory (`a34616dabea`), the display's reserve in pieces (`f81a60cdd0b`) and the order of a prompt's victims (`2fe5b7949ad`) |

## The first build did not start

The memory guard stops a start at 3 GiB available. It stopped both tries, and no request was answered.

| Start | Kernel cache | Stopped at (UTC) | Available | How far |
| --- | --- | --- | ---: | --- |
| 1 | empty, 633 kernels compiled in 90.5 s | 02:11:46 | 2.98 GiB | graph 32 of 52 |
| 2 | full | 02:12:53 | 2.99 GiB, 14 MiB short | the last group of graphs, about a second before ready |

**Causes.** Neither is new in the proven changes, and candidate-91 r16 with 5,640 slots would meet the same limit on this node:

1. **The screen.** Its picture lies in the display's reserve and splits the free part. The driver hands out whole blocks only, so the output table (`lm_head`) found no room, and 0.51 GiB of tables lay in ordinary memory:
   the weights took 9.44 GiB instead of 8.93.
2. **Free memory on the lists of single CPUs.** Linux does not count it as available, and neither does the guard. After the compile processes it was more than 1 GiB.

The same number of slots had been stopped on this node the night before, at 2.49 GiB while serving, with none of these changes (`experiments/2026-12-28-prompt-victims`). The recorded boots with 5,640 slots ran on dgx3.

## The second build starts

| | first build | second build | |
| --- | ---: | ---: | --- |
| empty kernel cache, available at graph 32 of 52 | 2.98 GiB | about 5.2 GiB | read from half-second samples |
| empty kernel cache, lowest before ready | stopped | **3.72 GiB** | ready after 115 s, first try |
| full kernel cache, lowest before ready | 2.99 GiB, stopped | **3.75 GiB** | |
| 633 kernels compiled in | 90.5 s | 52.2 s | |

"Empty" here means that the index of prepared kernels was missing, so all 633 were traced again. The node's cache very probably still had most of their compiled programs from earlier builds: starts with a truly empty cache took 345 s for the kernels on dgx4. How far the memory falls in such a start was not measured here.

By their own log lines: the display's reserve holds 1,960.0 MiB in 3 buffers (8 pieces), and the weights take 8.93 GiB, so **0.51 GiB**. The lists gave back 1.22, 1.33, 0.24, 1.28 and 0.03 GiB at five points of the start with an empty
cache, and 0.43 and 0.25 GiB with a full one. These are not to be added up: each is what lay there at that moment.

Against the start with a full cache the lowest point is 0.76 GiB better: 0.51 from the display's reserve, the rest from the lists. Against the start with an empty cache it is about 2.2 GiB at the same graph: nearly all that the lists give falls on
first starts, where the compile processes leave the memory behind.

## Answers

| | Result |
| --- | --- |
| 36 answers of start 1, 46 of start 2, temperature 0, against `base-2` of `experiments/2026-12-28-one-spark-gains/results/stack` | all the same, byte for byte |
| three recorded next turns | the same to the bit |
| a next turn around a start token that the model wrote itself, first answer ended after 63, 64 and 94 words | the same to the bit |
| conversations of 8,000 and 30,000 tokens after the restart, from the drive (7,936 of 8,078 and 29,696 of 30,078 tokens cached) | the same to the bit as computed whole, in 8.1 s instead of 11.8 and 7.7 s instead of 15.7 |
| the same two next turns from memory (8,064 and 30,064 cached), against computed whole | the same words, probabilities differ by up to 0.17 and 0.12 |
| slots without memory, errors, `io_uring_submit failed` | 0, 0, 0 |

**Why a turn from the drive equals the whole computation and one from memory does not.** This is no contradiction. A prompt runs layers 20 to 39 for its last 128 tokens only, by DeepSeek's design. Only whole blocks are on the drive in this build, and they
bring no rows of those layers, so a conversation from the drive replays its last 128 tokens just as a prompt computed whole does. A turn from memory has the rows of the turn before, which saw their whole window, and goes on from them. See
`experiments/2026-12-29-prompt-against-decode`, the first of its two causes; the second was a fault and is repaired in both builds. With the shared window blocks the ends of conversations come to the drive with those rows, so a turn from the drive will then
equal the one from memory.

## Speed

Words a second after the first one, and seconds to the first one. Recorded: `base-2` and `base-3` (dgx3, `bc9c20312fd`, 5,640 slots).

| | recorded | second build, start 1 | start 2 |
| --- | --- | --- | --- |
| one request, prose | 19.79, 19.90; 1.59 s | 19.59; 1.52 s | 19.63; 1.53 s |
| one request, code | 24.17, 24.08; 1.46 s | 23.69; 1.39 s | 23.71; 1.38 s |
| four, prose | 30.20, 30.34; 3.37, 3.40 s | 30.76; 2.87 s | 30.41; 2.85 s |
| four, code | 31.89, 32.01; 3.21, 3.20 s | 32.59; 2.96 s | 31.85; 2.89 s |
| after 366 to 2,955 tokens | 20.12, 20.17; 7.61, 7.62 s | | 20.45; 6.22 s |
| after about 41,400 | 20.23, 19.98; 19.0 s | | 19.18; 19.0 s |
| after about 138,400 | 19.50, 19.66; 45.1 s | | 18.66; 43.0 s |

**What got slower, and why.** The two stacks differ in both directions, so this is a comparison of builds, not of one change:

- **Kernels that the second build lacks.** The recorded stack has the head in two halves with one candidate a row (1.3 ms of about 142 a step by the GPU's marks, `2026-12-28-two-pass-head`), and attention and small kernels
  (0.8 to 0.9 ms of 114, `2026-12-28-kernel-limits-by-shape`). Together near 1.7%, calculated from their records.
- **The order of a prompt's victims (`2fe5b7949ad`).** It saves reads before the first token and costs some after it. While answering, one request reads 0.8% (prose) and 1.7 and 2.8% (code) more than recorded, and 5% more after prompts of 41,400 tokens.
  Two boots with that change alone against two without, on this node with 5,600 slots, show the same: 0.7 and 2.2% more reads with one request; after prompts of 3,000, 4,000, 12,000 and 30,000 tokens 4 to 12% more reads and answers of 64 tokens that are
  1.3, 4.0, 6.2 and 2.8% slower, while the first token comes 14, 13, 11 and 7.5% sooner. Prompt and answer together were faster at every size. How long the loss lasts in a longer answer is not measured.
- **After 41,400 and 138,400 tokens** the reads are 5 and 6% more. That fits the same change but does not prove it: such prompts have chunks with a plan, which keep their old order, and only their last chunk has none.

The even spread of a long prompt's misses (`45182f57d33`) is hardly the cause: in its own boots the first 48 tokens after such prompts were between 1.5% slower and 2.5% faster.

**Memory while answering:** lowest 3.41 GiB with one and four requests, 2.98 during the prompts of 366 to 2,955 tokens. The guard stops at 2 GiB there. The first build on dgx2 (no screen) had 2.96 GiB at such prompts.

## Unit tests before the start

13 files of the expert pool, the reader and the CPUs' lists on the merged tree: 149 passed. A second run beside other containers on the same cores failed in two tests of `test_cpu_lists.py`. They read the node's real lists, so other
programs disturb them; on cores of their own they passed twice.

## Cluster shapes

- **Acts on:** see the table of `experiments/2026-12-29-proven-for-candidate-91`; every change has its own row.
- **Measured on:** one Spark, 64 KiB pages, with a screen.
- **To test on the others:** the start on two, three and four Sparks with a full and an empty kernel cache, the answers against their recorded ones, and the display's reserve with a screen on one of the nodes.

## Files

`results/first` and `results/second`: what the script wrote, the memory available (lowest of each second, thinned), and of the engine's logs the lines about memory and kernels.
The complete logs hold addresses of the site and are not here.
