# The first closing comparison: what each side holds, and the limits, written before it runs

2026-12-29, 08:23 UTC. Question: is candidate-91 r19 anywhere slower than our best build? One Spark (dgx3), `closing.sh`, two counted starts each in the order best, candidate, candidate, best; about 105 minutes.

## The two sides

| | candidate | best |
|---|---|---|
| Commit | `60eac444d41`, candidate-91 r19 | `1a5ad7611dd` on `exp/2026-12-29-closing-best` |
| Image | `spark-ds41f:exp-candidate-91-r19`, as built for the candidate, with the package inside it | the same image, its own package mounted |
| Holds | rounds one to six. Its package and one-Spark profile are those of `8705c124767` (round six) without a difference; only the image is new | r19 and two changes that wait |
| Expert slots | 5,869, 563 of them lent to prompts | 5,927, 563 lent |
| Memory (`exp/2026-12-29-one-spark-memory`, `4da892fabea`) | - | 58 slots more; slots leave room for other processes; PyTorch's cache back when memory is low; prompts from 1,024 tokens borrow from the last slots |
| Read-ahead (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`, `aae0007ffbc`) | - | the drive reads the next layer's experts during a prompt's attention; marks of the L2 cache taken off inside the stream |
| Price for a drafted row | 0.20 | 0.20 |

Both waiting changes are in the best side only if their own tests pass first: the memory with at least 2.6 GiB available at the lowest on dgx1, the read-ahead with its second pair of boots. If one fails, best is r19 with the
other alone: `4da892fabea` (memory alone) or `dca8f5401f4` (read-ahead alone, `exp/2026-12-29-closing-best-read-ahead-only`), and this file says so before the first start. They merged without a conflict, but both change `expert_slots/cache.py`, so the unit tests of the joined commit run first.

The best build of this morning (`445c3f4be4d`, former price 0.38, 5,904 slots) is not run again. Its two recorded starts stay as a third column. It was ahead of round six with eight code requests (+4.1%) and while
copying (+1.4%), in one short start each.

## Expected

| Group | candidate against best |
|---|---|
| Decode without a long prompt before it | 0.6 to 2.3% slower (58 slots, three boots of their own branch) |
| Decode after 32,000 and 120,000 tokens | level to 2% slower: the slots help best, the read-ahead cost it 0.4 to 1.0% there in one pair |
| First token, up to 8,000 tokens | level |
| First token, 32,000 tokens | 15 to 20% later |
| First token, 120,000 tokens | 8 to 10% later |
| Answers | all the same |

So r19 is expected **not** to pass. The run then says how large the gap is and whether these two changes are all of it.

## Limits

1. **Passed** only as `accept.py` decides: no group slower than best beyond the scatter (at least 0.5% for decode, 1% for first tokens), all answers the same, no errors.
2. **The two changes explain the gap** if every group that fails lies in the ranges above, with 1% of tolerance. A failing group outside them is a gap that nobody has named yet, and gets a search of its own.
3. **The image is right** if r19 decodes as round six should by this morning's short starts, within 1% (eight requests 1.5%): one request 20.2 tokens a second with prose and 26.0 with code, eight 32.3 and 31.2, copying 38.6 and 47.7.
   These come from best's counted starts times round six over best in the short ones. Outside, image and package are compared first.
4. **Memory:** at least 2.6 GiB available while serving on the best side, 3.2 on the candidate's. Below that the side does not go out as it is, whatever its speed.
5. **The node:** heat counters of the drive 0, GPU clock 2,420 to 2,530 MHz in every group. `memory_state.sh` notes the free blocks before the first start; a reboot changed the mean by 0.2 to 0.4%, so it is no reason to repeat.

## The candidate moves

The revision that is locked when the comparison begins is the candidate side; r20 is being built (08:21 UTC). `same_as.sh CANDIDATE 8705c124767` says before the start what it changes on one Spark, and its result is added here. If its image differs in
more than `spark_ds41`, its commit is joined into the best side first, so that both sides run on one image. The limits stay.

Order on dgx3 from about 10:30 UTC: the second pair of the read-ahead, which decides whether it stays in the best side; the unit tests of the joined commit; then this comparison. The memory branch boots on dgx1 at the same time.

## After it

r19 is followed by candidates with the two changes. The comparison that has to pass is the one after the last of them.
