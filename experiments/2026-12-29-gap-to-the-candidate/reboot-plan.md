# Does a reboot make one Spark faster? Written before the first start

2026-12-29, 07:58 UTC, before the reboot of dgx3. Question of the owner: after days of work the free memory is broken up; does the engine run faster after a reboot?

**What runs.** Round six (`8705c124767`), the same build, image (`exp-candidate-91-r12`), profile (5,869 slots), requests and order as `round6-p1` this morning at 06:25 UTC. Two starts, `round6-p2`
as the first engine after the boot and `round6-p3` right after it. Nothing else changes on purpose. `after_reboot.sh` records the memory before, launched, ready and stopped; `memory_state.py` reads it.

**The memory before the reboot** (dgx3, up for 35 hours):

| | lower half | upper half |
|---|---|---|
| free, no engine (07:55) | 55.8 GiB | 62.3 GiB |
| of it in whole blocks of 2 / 32 / 128 / 512 MiB | 96 / 61 / 19 / 0% | 96 / 61 / 18 / 0% |
| GPU memory of the engine with the former price (07:54) | 55.2 GiB | 54.7 GiB |
| of it in whole blocks of 2 / 32 / 128 / 512 MiB | 95 / 60 / 17 / 0% | 95 / 62 / 17 / 0% |

For `round6-p1` itself no such map exists. Its log says that 19,200 MiB lay in blocks of 128 MiB and more; the start of 07:44 above had 19,456, so the state was about the same.

**Expected.**

- Memory: before the first start more than 100 GiB of the free memory in whole blocks of 512 MiB (a fresh dgx4 had 233 such blocks on 2026-11-21). How much is left before the second start is open.
- Speed: about 1 to 2% more in decode. The GPU read whole 512 MiB blocks at 263 GB/s and smaller pieces at 239 to 250 (dgx4, 2026-11-21), three Sparks lost 1.2% after their first start,
  and about two thirds of a step on one Spark are GPU work. The drive, which sets the rest, does not care.
- The first start reads its files cold, so it may take longer to become ready, and its first requests (warm-up, one-prose) may suffer.

**Rule.** For each start, the change against `round6-p1` in each of the seven groups, and the mean of the seven.

- *The reboot helps*: both starts have a mean of at least +0.8% and are faster in at least five of the seven groups. 0.8% is the largest spread between two starts of one build this morning.
- *It helps for one start only*: only the first start fulfils that. Then one engine start is enough to break the memory up again.
- *It does not help*: neither fulfils it.
- *Open*: only the second start fulfils it. Then a third start decides.

**Limits.** `round6-p1` is one start. A reboot changes more than the blocks (page cache, lists of the CPUs, drive temperature, uptime), so a gain is put down to the blocks only if the map shows them.
