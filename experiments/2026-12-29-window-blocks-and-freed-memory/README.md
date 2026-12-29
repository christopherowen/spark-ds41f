# The shared window blocks with the freed memory: does the number of slots fit?

Status: prepared, not run. **A test build, not for merging.** All parts are merged on their own.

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
3. Next turns from memory, and from the drive after a restart. With the ends of conversations on the drive, the second has to equal the first.
4. Every prompt above 24 tokens is answered. The prompt gaps and the order of a prompt's victims change the same lines, and a merge by Git alone fails there in every prompt.
5. Speed with one and four requests, against the two starts of the second build (`experiments/2026-12-29-second-boot`) and the recorded stack.

If an answer differs, the parts come out in this order: window blocks, prompt gaps, settings buffers.

## Commands

On a node with 64 KiB pages, whose hold names `window-and-memory`, from a checkout at `~/window-and-memory/repo`:

    bash experiments/2026-12-29-window-blocks-and-freed-memory/boot.sh ~/window-and-memory/out HHMM

## Cluster shapes

The numbers are for one Spark with 64 KiB pages (`tp1`). See the two branches for the other shapes.
