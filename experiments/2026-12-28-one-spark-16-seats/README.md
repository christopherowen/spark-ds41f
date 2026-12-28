# Sixteen requests at a time on one Spark

**Status: done. One Spark stays at 8.** Base commit: `13490b6d917` (candidate-91 r6). Shape: `tp1`.

One Spark runs 8 requests at a time (`experiments/2026-12-26-one-spark-seats`), so of sixteen that arrive together eight wait until an answer is done. The drive limits the total speed there, so more requests at a time should share it rather than add to it.

**One variable:** `sizing.max_num_seqs` 8 to 16. The token budget grows by 48 rows, which keeps the prompt chunk, and 48 slots pay for the graphs of the larger steps (24 rows took about 0.4 GiB, or 24 slots, going from 4 to 8).

## What is measured

Two boots of each profile, `seats-8.json` and `seats-16.json`, in turn. Temperature 0, 256 output tokens a request:

- one and four requests, prose and code: what the 48 slots cost;
- eight requests, prose and code;
- sixteen requests, half prose and half code: total speed, first token and time to finish of each;
- a short question that comes 15 s after eight 600-token answers have started.

**Sixteen is worth it** if the total speed at sixteen is not lower, one and four requests lose less than 1%, and the short question gains more than the sixteen lose in average time to finish.

## Commands

```
experiments/2026-12-28-one-spark-16-seats/arm.sh NAME PROFILE c1,c4,c8,c16,behind OUTDIR
```

with `seats-8` or `seats-16` for `PROFILE`.

The four boots ran on dgx3 on 2026-12-28 with the r6 image, in the order `seats-8-64k-1`, `seats-16-64k-1`, `seats-16-64k-2`, `seats-8-64k-2`. That node has 64 KiB pages.

## Result

Tokens per second after the first token, all requests together (both boots):

| | 8 at a time | 16 at a time | change |
| --- | --- | --- | --- |
| prose, 1 request | 17.53, 17.59 | 17.56, 17.50 | -0.2% |
| code, 1 request | 21.60, 21.61 | 21.34, 21.43 | -1.0% |
| prose, 4 requests | 26.99, 26.83 | 26.37, 26.50 | -1.8% |
| code, 4 requests | 29.37, 29.70 | 28.55, 29.03 | -2.5% |
| prose, 8 requests | 25.98, 25.93 | 25.27, 24.55 | -4.0% |
| code, 8 requests | 22.49, 22.56 | 22.83, 21.60 | -1.4% |
| 16 requests | 15.05, 14.80 | 14.40, 13.92 | -5.1% |
| 8 long answers and the short question | 15.19, 15.43 | 14.67, 14.76 | -3.9% |

| seconds | 8 at a time | 16 at a time |
| --- | --- | --- |
| 16 requests: average time to finish | 199, 201 | 269, 281 |
| 16 requests: the last one finishes | 278, 282 | 293, 302 |
| 16 requests: first token of the later eight | 143, 141 | 9.4, 9.2 |
| short question: first token | 209, 209 | 3.6, 3.2 |
| short question: finished | 249, 246 | 36, 38 |
| eight long answers beside it: average time to finish | 288, 284 | 298, 296 |

Lowest free memory: 6.6, 7.3 GiB with 8, 7.1, 7.4 GiB with 16. Every answer of one, four, eight and sixteen requests was the same in all runs of that group.

## Conclusion

Not worth it by the rule above. The total at sixteen is lower and four requests lose about 2%, because the drive does not get faster and 48 slots are gone. Only the short question gains: it no longer waits for a long answer to end. The sixteen take longer on average, since all of them share the drive until the end instead of eight finishing early.

The wait of a short question behind long ones is a real cost of 8 at a time. More seats is an expensive way to remove it.
