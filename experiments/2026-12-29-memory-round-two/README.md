# Two parked memory changes on the common tip

Status: joined and checked line by line; no test and no engine has run on it yet.

Base: `ca6f794b0e0` (`exp/2026-12-29-proven-next`: candidate-91 r18 with the shared window blocks, the settings buffers, the reader's repair and the prompt gaps). This branch only joins two
changes for one visit to a node; each has its own branch and record.

| Change | Branch | What it should give on one Spark |
|---|---|---|
| Steps of 1,024 to 4,095 rows borrow 900 MiB from the last slots, and as many slots as fit come back after a long prompt | `exp/2026-12-29-memory-of-middle-prompts`, on this base as `exp/2026-12-29-middle-prompts-on-proven` | about 0.8 GiB more at the tightest point while serving, calculated |
| 1 GiB instead of 1.5 for each compile process of a start | `exp/2026-12-29-compile-process-memory` | about a minute less for a first start, calculated |

The first change is there for more slots: what such a step borrows need not lie free. So `new` has 58 slots more, 5,927 instead of 5,869 (`tp1-more.json`), and the memory left free at the
tightest point should stay about the same.

## Expected, written before the first boot (29 December, 03:34 UTC)

- **Decode:** 0.5 to 1.5% more with one and with four requests. 141 more slots gave 1.2 to 4.3% (`2026-12-28-one-spark-gains`); 58 are 41% of that. One pair of boots cannot show it: two
  boots of the same build have differed by up to 1%. Two pairs can only if all four boots fall in line.
- **Answers:** all equal to the recorded ones.
- **Lowest available memory while serving:** within 0.2 GiB of `old`. A step of 1,024 to 4,095 rows borrows about what the 58 slots took.
- **First start:** about a minute shorter, if the compile takes most of it. The boots of `5476c4f6747` needed 43 s for 625 traced kernels whose binaries were cached.
- **Where it can hurt:** a prompt of 1,024 to 4,095 tokens that comes while an answer runs. The last 59 slots then lose their memory, the GPU stops when it goes and when it comes back (about
  30 ms together, calculated), and the running answer reads again what it misses. `while_answering.py` measures it: four such prompts beside one answer of 700 tokens, twice, then the answer alone.

**The memory is missed, and the change is wrong as it is, if** on both `new` boots the answer with prompts beside it is slower than on both `old` boots by more than the answer alone is faster,
or if its longest gap grows by more than 0.1 s, or if the first token of those prompts comes more than 2% later. Then the slots should lend only when no answer runs, or keep the memory longer
when prompts follow one another.

## The visit

`visit.sh` boots `old-1 new-1 new-2 old-2`, about 45 minutes, so that a stop half way leaves one pair; the first two are first starts with an empty kernel cache. After its own prompts each boot
runs the recorded prose and code prompts with one and four requests, for speed and for the answers, then `while_answering.py`. The first prompts are those of
`2026-12-29-memory-of-middle-prompts/client.py`, the table is made by that folder's `table.py`.

## Cluster shapes

- Acts on: the first change only on one Spark (`prefill_memory_slots`); the second on the start of every shape.
- Measured on: nothing yet.
- To test on the others: one first start each, with the lowest available memory.
