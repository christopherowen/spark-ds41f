# The shared window blocks with the freed memory: does the number of slots fit?

Status: run on dgx1 on 2026-12-29, 03:08 to 03:37 UTC, one boot and its restart. **5,869 slots fit, every recorded answer came back, and nothing is slower than in the build before.** One fault of the lent slots found, with its repair on a branch of its own.

Base: `35d8600ec93` (`exp/2026-12-29-proven-next-prompt-gaps`), the common tip of all proven changes on candidate-91 r17. This branch adds only this folder and the profile in it. The parts that no engine has run together before:

| Part | Branch | What it frees | Slots |
| --- | --- | --- | ---: |
| shared window blocks | `exp/2026-12-29-shared-window-blocks-on-proven` | KV memory from 2,751,463,424 to 1,148,313,600 bytes | +88 |
| prompt gaps | `exp/2026-12-29-prompt-gaps-on-victims` | nothing; the first token of long prompts comes sooner | 0 |
| settings buffers, room for every queued read, no shared pool of KV values | see the table of `experiments/2026-12-29-proven-for-candidate-91` | nothing | 0 |
| freed memory | `exp/2026-12-29-freed-memory-for-candidate-91` | buffers, tables and program copies, about 2.4 GiB | +141, to 5,781 |

The window blocks and the freed memory change the number of expert slots on one Spark, so one boot has to show that both numbers fit together: **5,869 slots, 563 of them for prompts, KV 1,148,313,600 bytes**. All three are calculated.

The freed memory alone was measured on dgx4 (5,781 slots, `48d4f7a4829`): 3.60 GiB available at the lowest point of the start, 3.66 with four requests, 3.68 after rising lengths to 4,095 tokens,
3.03 after three prompts with the scores of their tokens. This boot should give the same values, because the 88 slots take what the smaller KV memory gives (1.49 GiB each).

## What the boot has to show

1. At least 3.3 GiB available while starting and 2.71 GiB while serving. The prompts that leave the least: just under 4,096 tokens right after one of 30,000, about 138,000 tokens, eight rising lengths, three prompts with scores, and nearly the full context. The last one is
   new: the freed memory keeps only those rows of the position tables that are in use, and a full context uses all of them (448 MiB).
2. The recorded answers at temperature 0 again, 16 alone, 16 in groups of four and the long ones.
3. Next turns from memory, and from the drive after a restart. (Written before the boot: "With the ends of conversations on the drive, the second has to equal the first." That was wrong, see below.)
4. Every prompt above 24 tokens is answered. The prompt gaps and the order of a prompt's victims change the same lines, and a merge by Git alone fails there in every prompt.
5. Speed with one and four requests, against the two starts of the second build (`experiments/2026-12-29-second-boot`) and the recorded stack.

If an answer differs, the parts come out in this order: window blocks, prompt gaps, settings buffers.

## Results

`7.0.0-1027-nvidia-64k`, a screen connected, code `1e6f109fa1a` (`results/`). Its unit tests passed before the boot: the experts' list 440, the runner's list 2,765 (6 skipped).

**Start.** Ready at the first try in 113 s, and in 60 s the second time. In the first start the index of prepared kernels was missing and all 633 were traced again, but the node's cache very probably still had most of their compiled programs from earlier builds: 378 took 35 s with four processes. So this is not the time, nor the lowest memory, of a site's first start. That was measured with the same code on dgx4 (`84301477269`): 423 s with a truly empty cache, 344 of them compiling, lowest memory available 4.54 GiB. An empty cache together with a connected screen, as on dgx1, was not tried. Lowest memory available 4.14 GiB, against 3.72 GiB with 5,640 slots in the build before.

**Answers.** 36 of 36 and 19 of 19 as recorded. Three recorded next turns the same to the bit, also the turns after a start token. No error, no failed read.

**Next turns from the drive**

| What | From the drive, tokens cached | Compared with |
| --- | --- | --- |
| second turn after the restart, 8,078 and 30,078 tokens | 7,936 and 29,696 | the same turn computed whole: the same to the bit |
| third turn after a prompt of nearly the full context, 8,136 and 30,136 tokens | 8,134 and 30,134 | the same turn from memory: the same to the bit |

After a restart the drive has whole blocks only. The list that outlives a restart does not keep the names of the ends (`kv_offload/ends.py`), so such a turn computes up to 384 tokens more and equals the one computed whole.
In one run the ends do come back: a prompt of 1,046,941 tokens needs all blocks of the pool, and after it both conversations went on from their last tokens in 3.2 and 2.6 s, against 11.8 and 14.1 s computed whole.
The engine counts these hits as hits in memory; that they came from the drive follows from the size of the pool, not from a counter.
The third turn from memory and the one computed whole choose another word at word 20 and at word 0. In both the two words are almost level (0.904 against 0.972, and 0.970 against 0.905 computed whole). That difference between
rows as they were decoded and rows computed as a prompt is not new, see `experiments/2026-12-29-prompt-against-decode`.

**Speed**, tokens a second and first token, one start of each group:

| | recorded stack, two boots | build before, two starts | this build | against the build before |
| --- | ---: | ---: | ---: | ---: |
| one request, prose | 19.79 / 19.90, 1.59 s | 19.59 / 19.63, 1.53 s | 19.95, 1.45 s | +1.7%, 5% sooner |
| one request, code | 24.17 / 24.08, 1.46 s | 23.69 / 23.71, 1.39 s | 24.39, 1.31 s | +2.9%, 5% sooner |
| four requests, prose | 30.20 / 30.34, 3.39 s | 30.76 / 30.41, 2.86 s | 31.87, 2.77 s | +4.2%, 3% sooner |
| four requests, code | 31.89 / 32.01, 3.21 s | 32.59 / 31.85, 2.93 s | 34.38, 2.84 s | +6.7%, 3% sooner |
| after 366 to 2,955 tokens | 20.12 / 20.17, 7.62 s | 20.45, 6.22 s | 21.86, 5.89 s | +6.9%, 5% sooner |
| after 41,400 tokens | 20.23 / 19.98, 19.03 s | 19.18, 18.98 s | 20.05, 18.74 s | +4.5%, 1% sooner |
| after 138,400 tokens | 19.50 / 19.66, 45.11 s | 18.66, 42.95 s | 18.94, 42.18 s | +1.5%, 2% sooner |
| 1,046,941 tokens | | | 13.7, 288.0 s | |

One start is no interval: the two starts of the build before differ by up to 2.3% with four requests. Against the recorded stack the answers after 138,400 tokens stay 3.3% slower, which is the order of a prompt's victims.

**Memory while serving**, lowest available:

| | GiB |
| --- | ---: |
| one and four requests | 4.07 |
| rising lengths, 300 to 4,090 tokens | 3.44 (3.57 with the CPUs' lists) |
| three prompts with the scores of their tokens after them | 2.91 (3.03) |
| the prompt of nearly the full context after those | 3.00 |
| short and middle prompts after all of these | 2.47 |

The lowest value is below the 2.71 GiB asked for, and 0.47 GiB above the memory guard's limit. It came after the prompt of nearly the full context. With all slots back, 2.96 GiB were available then, against 3.97 before it. 0.44 GiB of that are position tables that only a full context needs; **where the other 0.6 GiB go is open.** They went within seven seconds, 03:24:47 to 03:24:54, while the server answered the `/tokenize` calls for the long text; the tokenizer alone keeps 0.18 GiB of it (`2026-12-29-round-four`).
(A first version of this record named the 0.77 GiB that PyTorch keeps for three prompts with scores. That does not hold: the engine empties PyTorch's cache when the lent slots take their memory back, and at 03:23:23, before the full prompt, the level was up to 3.97 again.)
The 88 slots do not cause it by the calculation: they take what the smaller KV memory gives.

**With more than three prompts with scores it does not level off, it goes on falling.** Not from this boot, which sent three: 14 prompts of 100 to 787 tokens took 4.7 GiB on one Spark (`exp/2026-12-29-shared-window-blocks`), more than the 3.44 GiB
that ordinary prompts leave here. Every prompt with scores that is longer than all before it, up to 1,024 tokens, takes a new block of its own size, 505 KiB a token, and the old one stays unused. Between 3.44 GiB and the guard's 2 GiB
is room for about 3,000 such tokens: by this count six prompts of 330, 450, 560, 700, 800 and 1,010 tokens in a row (3,850 tokens, 1.9 GiB) end the engine, with 5,869 slots as with the numbers before. Calculated, not tried. A prompt of 1,024 tokens or more in between, with or without scores, gives the blocks back. In pieces of 256 rows (`exp/2026-12-29-prompt-scores-in-pieces`) every block has the same size.
During the 560 and 800 token prompts with scores a second conversation ran, because a hold of mine in the script came too early; the 2.91 is with two requests at once.

**A fault found: the lent slots came back late.** After the full prompt and after the long ones, 563 slots stayed without memory for up to 107 s ("10.17 GiB is available and they need 7.22 (0.11 more waits on the lists of other CPUs)"),
nine refusals in all, by at most 0.1 GiB. The engine then serves with 5,306 slots; the row after 1,046,941 tokens, the one after 138,400 tokens and the `edge` prompts ran like that, at least in part.
What was missing lay on the lists of other CPUs each time. Repair: `exp/2026-12-29-slots-back-with-all-lists`, which brings those lists back first when they decide.

For that reason the `edge` prompts, just under 4,096 tokens right after 41,400, did not test the tight case here: the slots had no memory while they ran (9.5 GiB available). The rising lengths did.

## Commands

On a node with 64 KiB pages, whose hold names `window-and-memory`, from a checkout at `~/window-and-memory/repo`:

    bash experiments/2026-12-29-window-blocks-and-freed-memory/boot.sh ~/window-and-memory/out HHMM

`ends_from_drive.py URL out/saved.json` ran by hand between the full prompt and the group after it, and once before the full prompt (`results/boot-2/ends-*.txt`).

## Cluster shapes

- **Acts on:** the numbers are for one Spark with 64 KiB pages (`tp1`). The code of the tip acts on all shapes; see the table of `experiments/2026-12-29-proven-for-candidate-91`.
- **Measured on:** one Spark.
- **To test on the others:** the ends on the drive and the full context on two and four Sparks (`experiments/2026-12-28-shared-kv-blocks`, "Cluster shapes").
