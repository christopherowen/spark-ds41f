# Two parked memory changes on the common tip

Status: joined and checked line by line; no test and no engine has run on it yet.

Base: `1e6f109fa1a` (`exp/2026-12-29-common-boot`: candidate-91 r17, the proven changes, the freed memory, the shared window blocks). This branch only joins two
changes for one visit to a node; each has its own branch and record.

| Change | Branch | What it should give on one Spark |
|---|---|---|
| Steps of 1,024 to 4,095 rows borrow 900 MiB from the last slots, and as many slots as fit come back after a long prompt | `exp/2026-12-29-memory-of-middle-prompts`, on this base as `exp/2026-12-29-middle-prompts-on-proven` | about 0.8 GiB more at the tightest point while serving, calculated |
| 1 GiB instead of 1.5 for each compile process of a start | `exp/2026-12-29-compile-process-memory` | about a minute less for a first start, calculated |

The first change is there for more slots: what such a step borrows need not lie free. So `new` has 58 slots more, 5,927 instead of 5,869 (`tp1-more.json`), and the memory left free at the
tightest point should stay about the same.

`visit.sh` boots `new-1 old-1 old-2 new-2`, about 45 minutes; the first two are first starts with an empty kernel cache. After its own prompts each boot runs the recorded prose and code
prompts with one and four requests, for speed and for the answers. The prompts are those of `2026-12-29-memory-of-middle-prompts/client.py`,
the table is made by that folder's `table.py`.

## Cluster shapes

- Acts on: the first change only on one Spark (`prefill_memory_slots`); the second on the start of every shape.
- Measured on: nothing yet.
- To test on the others: one first start each, with the lowest available memory.
