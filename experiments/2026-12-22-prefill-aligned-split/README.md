# Split the prefill overlap on whole mHC chunks

**Status: not built, not measured on a GPU.** Base commit: the idle-steering overlap fix (`8f4ccc31845`). Without that fix the overlap does not run and this change does nothing.

**One variable:** the rows of the first half in `ab_ffn_split`.

## Why

mHC runs in launches of 512 rows. At 18,432-token chunks each rank holds 4,608 rows, which split 2,624 / 1,984. Those halves need 6 + 4 launches where the rows need 9, and the first half ends in a 64-row launch. The old rule only kept chunks whole when the rows were a multiple of 1,024.

| Rows a rank | Prefill chunk | Old split | Launches | New split | Launches |
|---:|---:|---|---:|---|---:|
| 4,096 | 16,384 | 2,560 / 1,536 | 8 | 2,560 / 1,536 | 8 |
| 4,608 | 18,432 | 2,624 / 1,984 | 10 | 2,560 / 2,048 | 9 |
| 5,120 | 20,480 | 3,200 / 1,920 | 11 | 3,072 / 2,048 | 10 |
| 9,216 | 36,864 | 5,760 / 3,456 | 19 | 5,632 / 3,584 | 18 |

The gain is small. In the r13w trace (18,368-token chunks, halves of 2,624 and 1,968 rows) the 64-row launch pair takes 80 us, about 41 us more than those rows cost inside a full launch. Over the 20 layers a chunk runs, that is 0.8 ms of a 1,050 ms chunk, under 0.1%. The larger second half also changes how much of each gather is hidden, which only a trace shows.

The rule needs rows that are a multiple of 512. A 131K prompt gets them on 1221, whose 18,624-token budget gives 18,432-token chunks. It would not have on r13p to r13w, whose 18,560 budget gave 18,368. A prompt's last chunk is rarely a multiple and keeps the old split.

## Checks

`test_overlap_halves_keep_mhc_chunks_whole` covers every multiple of 512 from 2,048 to 9,216 rows. It ran here with stand-ins for vLLM and TileLang; the package's own suite has not run.

## To measure

`prefill.json`: the control is the idle-steering image, then this image twice. The expected gain is below what time to first token resolves, so judge it on one trace of each arm: launches and mHC time a layer, and the wait before each half's shared experts.
