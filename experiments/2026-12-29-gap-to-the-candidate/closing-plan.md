# The first closing comparison: what each side holds, and the limits, written before it runs

2026-12-29, 11:32 UTC (rewritten for candidate-91 r20 before the first start). Question: is candidate-91 r20 anywhere slower than our best build? One Spark (dgx3), `closing.sh`, two counted starts each in the order best, candidate, candidate, best; about 105 minutes.

## The two sides

| | candidate | best |
|---|---|---|
| Commit | `a4c9f246de4` (`8a85b519856` package), candidate-91 r20 | `b7dc675ec39` on `exp/2026-12-29-closing-best` |
| Image | `spark-ds41f:exp-candidate-91-r20`, as built for the candidate, with the package inside it | the same image, its own package mounted |
| Holds | rounds one to six plus `exp/2026-12-29-one-spark-memory` (`bb159ad7f46`) | r20 plus `exp/2026-12-29-read-ahead-in-attention-for-candidate-91` (`aae0007ffbc`) |
| Expert slots | 5,927, 563 of them lent to `>= 4,096`-row prompts, 59 to `1,024..4,095` | 5,927, 563 lent (`59` to `1,024..4,095`) |
| Memory (`exp/2026-12-29-one-spark-memory`, `bb159ad7f46`) | in r20 (passed post-reboot on screen-connected `dgx1` in `new-3`, `MemAvailable >= 3.02 GiB`) | in r20 |
| Read-ahead (`exp/2026-12-29-read-ahead-in-attention-for-candidate-91`, `aae0007ffbc`) | - | the drive reads the next layer's experts during a prompt's attention; marks of the L2 cache taken off inside the stream (`_reader.c`, `cache.py`, `model_state.py`, `tilelang/mhc.py`) |
| Price for a drafted row | 0.20 | 0.20 |

`exp/2026-12-29-one-spark-memory` passed its qualification on screen-connected `dgx1` (`new-3`, `>= 3.02 GiB` available across all 62 requests and `1M` `/tokenize` counts) and is already in r20, so only `read-ahead` (`aae0007ffbc`) separates `candidate` and `best` (provided its second pair on `dgx3` passes; if `read-ahead` failed, `candidate` and `best` would be identical and no comparison for r20 would be needed). Both change `expert_slots/cache.py`, so `closing-tests.sh` runs on `b7dc675ec39` first.

The best build of this morning (`445c3f4be4d`, former price 0.38, 5,904 slots) is not run again. Its two recorded starts stay as a third column. It was ahead of round six with eight code requests (+4.1%) and while copying (+1.4%), in one short start each.

## `same_as.sh a4c9f246de4 8705c124767`

- `packages/spark_ds41/spark_ds41`: 4 files differ (`one-spark-memory`: `cache.py`, `model_state.py`, `tilelang/prepare.py`, `cluster_features.py`)
- `spark_ds41f`: 1 file differs (`image_code.py`)
- `scripts`: 1 file differs (`recipe.py`)
- `config/cluster.json`, `releases/spark-ds41f-1221`: the same
- `experiments/2026-12-27-candidate-91/tp1.json`: `global_slots` `5869 -> 5927`, image `spark-ds41f:exp-candidate-91-r18 -> spark-ds41f:exp-candidate-91-r20` (`spark_ds41.tree` `41bece046dda`, `sparknet.tree` `1a74aef1ff11`)

## Expected (rewritten for r20)

Because r20 already holds the 58 extra slots and memory changes of `one-spark-memory`, the 0.6 to 2.3% decode gap of r19 is gone; only the `read-ahead` difference remains:

| Group | candidate (r20) against best (r20 + read-ahead) |
|---|---|
| Decode without a long prompt before it | level (within boot-to-boot scatter) |
| Decode after 32,000 and 120,000 tokens | level to 1.0% faster on candidate (`read-ahead` was 0.4 to 1.0% slower there in its first pair) |
| First token, up to 8,000 tokens | level |
| First token, 32,000 tokens | 15 to 20% later on candidate |
| First token, 120,000 tokens | 8 to 10% later on candidate |
| Answers | all the same |

So r20 is expected **not** to pass on the 32,000- and 120,000-token first-token groups until `read-ahead` lands, and to be level on all pure decode groups.

## Limits

1. **Passed** only as `accept.py` decides: no group slower than best beyond the scatter (at least 0.5% for decode, 1% for first tokens), all answers the same, no errors.
2. **The read-ahead explains the gap** if every group that fails lies in the ranges above, with 1% of tolerance. A failing group outside them (in particular any pure decode loss beyond scatter) is an unnamed gap and gets a search of its own.
3. **The image is right** if r20 decodes at round six plus the 58-slot gain (+0.6 to +2.3%), within 1% (eight requests 1.5%): one request about 20.3 to 20.4 tokens a second with prose and 26.2 with code, eight about 32.6 and 31.5, copying about 38.9 and 48.1. Outside, image and package are compared first.
4. **Memory:** at least 2.6 GiB available while serving on **both** `best` and `candidate` (both serve with 5,927 slots, `slots-leave-room` and `cache-back-when-low`). Below that the side does not go out as it is, whatever its speed.
5. **The node:** heat counters of the drive 0, GPU clock 2,420 to 2,530 MHz in every group. `memory_state.sh` notes the free blocks before the first start; a reboot changed the mean by 0.2 to 0.4%, so it is no reason to repeat.

## After it

Once `read-ahead` and the remaining Step 2 changes land in the candidate, `closing.sh` runs once more; that final comparison must pass across every group.

## Result of the r20 closing comparison on dgx3 (29 December, `results/r20-closing.txt`)

838 GPU unit tests passed (`closing-tests.sh b7dc675ec39 a4c9f246de4`), followed by two counted starts of each side (`best-1`, `candidate-1`, `candidate-2`, `best-2`). All four starts produced `79 of 79` identical answers, `0` start tokens inside answers, `0` failed requests, `0` log errors, and `MemAvailable >= 3.70 GiB` while serving (`3.70 / 3.79 GiB` on `best`, `3.80 / 3.79 GiB` on `candidate`).

Every group matched the expected ranges above:
- Pure decode without a long prompt before it: level within scatter (`one prose -0.0%`, `one code +0.1%`, `four prose -0.0%`, `four code +0.3%`, `eight prose +0.3%`, `eight code -1.0%` vs `2.1%` scatter, `copying prose +0.1%`, `copying code +0.0%`, `editing code -0.2%`, `editing prose -0.9%` vs `1.5%` scatter).
- Decode after `32,000` and `120,000` tokens: `-0.0%` and `+0.8%`.
- First token up to `8,000` tokens: `+0.1%` (`2,000`) and `-0.6%` (`8,000`, within `1.0%` scatter).
- Only groups slower beyond scatter (`results/r20-closing-accepted.txt`): `32,000` first token `-16.8%` (`13.76 s` vs `11.44 s`, `2,325` vs `2,795 tok/s`) and `120,000` first token `-6.6%` (`37.00 s` vs `34.55 s`, `3,243` vs `3,473 tok/s`), confirming `exp/2026-12-29-read-ahead-in-attention-for-candidate-91` (`25ec6b584fc`) accounts for the entire difference between `r20` and `closing-best`.
