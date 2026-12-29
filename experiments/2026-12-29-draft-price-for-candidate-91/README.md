# The price of an added draft on one Spark, for candidate-91

**State: proven on the older one-Spark stack, two boots with it and two without: the whole set takes 2.5% less time, all answers are the same.** The confirming boot on this branch's own base is clear too: +1.5 and +1.9% with one request, 42 of 42 answers the same (below). Unit tests passed: 954, none failed.

- **Base commit:** `84301477269` (`exp/2026-12-29-proven-next`): candidate-91 r18 with the shared window blocks and 5,869 slots on one Spark. The merge adds the same lines as on r18 itself (`274d3c7a116`) and on the proven branch `5476c4f6747`.
- **One variable:** `adaptive_verification_row_cost`, the share of a step's fixed time that the engine charges for one more row to check. Before, one Spark fitted it to step times while it served and started at 0.38. Now it is 0.2,
  and nothing is fitted: 0.45 in the step that an answer's first token waits for, and 0.7 of it for rows past the 32nd. A profile that still says 0.38 on one Spark is refused with that hint.
- **Changes:** `fix-draft-price` (`a63c35b9f47`), with its tests in this branch's names. Record of the boots, the replays and the rules: `experiments/2026-12-28-draft-price-boots` on `exp/2026-12-29-eviction-boots`.
- **Fitted offline:** the three numbers come from replays of recorded answers, not from serving. No model weights and no drafter change; the answers at temperature 0 stay the same.

## Why

The engine checks one more draft if its expected tokens, divided by the time it adds, beat the average rate. For that it needs the time of an *added* row.

**0.38 charged every added draft what an average row costs, 20 ms. Over a whole answer an added draft costs about 6 ms, because the experts it reads are mostly the ones that the next step then no longer has to read, and it saves 0.28 of a step, 15 ms.**

- A step takes 52.8 ms (± 0.7) + 1.18 ms (± 0.01) for each missing expert, R² 0.997. That is a fit to the 40 single requests of the two boots without the change (four of the warm-up, eight of prose and eight of code in each, 256 tokens), one mean step a request,
  weighted by its steps. A term for the rows themselves comes out at 1.4 ± 1.2 ms.
- An average row misses 17 experts in prose: 20 ms, 0.38 of the fixed part.
- In the step that checks it, an added draft misses 12 more experts in prose and 15 in code, 14 and 17 ms. Over the whole answers it reads 5 more, 6 ms: the others are read earlier, not more often.
- The added drafts are right in 28% of the cases in prose and 29% in code. Each one that is right saves a step.

| one request, two boots each | rows a step | tokens a step | ms a step | missing experts a step | last draft right | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| prose, fitted from 0.38 | 2.37 | 1.99 | 100.5 | 40.4 | 0.66 | 19.84 |
| prose, 0.2 | 2.70 | 2.13 | 105.8 | 44.4 | 0.46 | 20.11 |
| code, fitted from 0.38 | 3.89 | 3.46 | 143.2 | 76.5 | 0.77 | 24.16 |
| code, 0.2 | 4.45 | 3.76 | 154.1 | 84.6 | 0.60 | 24.43 |

"Last draft right" is from two answers a boot that are not timed, 130 to 194 steps an entry. The added time brings 25 tokens a second in prose and 28 in code, against 20 and 24 on average. That is the rule: one more draft pays as long as its expected tokens,
divided by the time it adds, beat the average rate.

The fit had a second fault: it measured time between steps, so pauses between requests changed the price, and the number of drafts depended on the clock. In the two boots without the change 17 of 22 single requests checked different numbers of drafts; with
it none did.

**0.15 is closed.** It is up to 0.7% better than 0.2 in the replay, for prose with one request, if the last draft is right more often than the replay says. It is right less often: 0.46 and 0.60, against 0.53 and 0.68 in the replay.

## Results

Two boots of each on dgx4, 29 December, on the older one-Spark stack: `03bfb28891e` without the change, `b0af621d580` with it. All 64 answers of a boot are the same in all four.

| Decode, tok/s | without | with | |
|---|---:|---:|---:|
| one request, prose | 19.85 / 19.82 | 20.11 / 20.12 | +1.4% |
| one request, code | 24.19 / 24.14 | 24.42 / 24.43 | +1.1% |
| four requests, prose | 30.45 / 30.75 | 31.57 / 31.50 | +3.1% |
| four requests, code | 31.99 / 32.10 | 32.47 / 32.48 | +1.4% |
| four of prose after copies | 28.43 / 28.39 | 29.52 / 29.73 | +4.3% |
| four of code after copies | 31.14 / 31.21 | 32.86 / 33.18 | +5.9% |
| one copy | 35.31 / 35.28 | 35.47 / 35.49 | +0.5% |
| two copies | 35.29 / 35.01 | 34.78 / 34.78 | **-1.1%** |
| four copies | 29.27 / 29.33 | 32.10 / 32.16 | +9.6% |
| two copies and two questions | 25.34 / 25.26 | 25.78 / 25.89 | +2.1% |
| eight requests | 25.66 / 25.41 | 26.26 / 26.02 | +2.4% |
| **all groups, s** | **906.2 / 907.0** | **884.1 / 883.6** | **-2.5%** |

**Losses.** Two copies at once, 1.1%. The first token comes 2.9% later with two copies beside two questions (11.44 s against 11.11) and 0.8% later with four copies; the others are level or sooner. By the rules written before the boots two checks fail for the
copies (two not slower, and four with at least 13 drafts a step: 12.7).

**Two copies.** All their drafts are right, and still a token misses more experts with more drafts: 19.7 instead of 19.4, in steps of 29 rows instead of 27. The suspected cause is in the replays of the boots' record: steps of 28 to 32 rows use more than half of the
slots, and the rule for a decode step then evicts experts that the step before used and the next one needs. From 33 rows on another rule holds them, which is why four copies gain. The hold of the step before's experts removes it in the replay
(`exp/2026-12-28-hold-last-step`, not proven).

## Tests

`tests/v1/spec_decode/test_adaptive_verification.py`, `tests/test_cluster_features.py`. Host tests of the repository with the same change on `818b1f46a04`: 1,392, none failed.

## Confirming boot on this base

The base also has the order of a prompt's victims and 229 more slots, which change how many experts an added draft misses, so the boots of the older code do not settle rows, tokens and time a step here. `confirm.sh OUTDIR HOLDER` starts this checkout's code in the
image of r12 (`boot.json`, as the proven branch did for its first start), sends the prose and code questions alone and four at once and copying requests four and two at once, counts each step's drafts for two answers, and prints the numbers a step. About thirteen minutes.

    COPIES=~/draft-price-copies/without-1/client.json bash experiments/2026-12-29-draft-price-for-candidate-91/confirm.sh ~/draft-price-confirm-out "$HOLDER"

Comparison: `boot-1` of `experiments/2026-12-29-window-blocks-and-freed-memory`, the same code without the change, with the same client and questions, on dgx1. It checked 2.41 rows a step in prose and 4.14 in code, for 2.01 and 3.55 tokens, and wrote
19.84 and 24.37 tokens a second with one request, 31.87 and 34.38 with four. Expected here with one request: 2.7 to 2.8 rows and 2.1 to 2.2 tokens in prose, 4.4 to 4.6 rows and 3.8 to 3.9 tokens in code, every answer the same, and no group slower
by more than two boots of one build differ (2.3% with four requests). The copies are not in the recorded boot; they are compared with another start of the base on the same node (`COPIES`).

**Result, 29 December, 04:58 to 05:11 UTC on dgx4, `2534be48553`: clear.** 42 of 42 answers the same, no error in the log, 4.04 GiB free at the lowest point (3.83 without the change).

| Tokens a second | without | with | |
|---|---:|---:|---:|
| One request, prose | 19.84 | 20.14 | +1.5% |
| One request, code | 24.37 | 24.82 | +1.9% |
| Four, prose | 31.87 | 32.24 | +1.2% |
| Four, code | 34.26 | 34.27 | 0 |
| Four copying requests | 30.02 | 30.66 | +2.2% |
| Two copying requests | 37.31 | 37.21 | -0.3% |

- The first token is level or up to 1.5% sooner (at most 0.4% later, one code question), and 8% sooner with four copying requests.
- Prose checks 2.70 rows a step for 2.13 tokens, code 4.45 rows for 3.76, close to what was expected. An added draft reads 4.2 experts in prose and saves 0.29 steps; in code it reads none more over a whole answer and saves 0.45.
- The gain with four copying requests is much smaller than on the older stack (+9.6%), and the loss with two is 0.3% instead of 1.1%. One boot cannot tell that from zero. Without the change, two copies run 12.7 drafts a step and with it 13.5,
  all of them right, for 18.2 and 18.3 experts a token.
- One boot with and one without, on two nodes for the first four rows and on one node for the copies. Two boots of one build differ by up to 2.3% with four requests.

Files: `results/` (`with-1`, the copies without the change, `steps.txt`, `compare.txt`).

## Other prices, with the measured time of a step

Question: should a row cost more in steps that are already wide, where one more draft reads as many experts as before but the drive sets the pace? **No. 0.20 stays, and the price for wide steps is closed.** Replays only, no boot.

**What a step takes.** 332 steps of eight requests, recorded in the engine on one Spark (`replay/step_time.py`), none with a prompt in it:

    ms = 58 + 1.44 x experts read on demand + 0.77 x experts read ahead        R2 0.998
    ms = 21 + 1.40 x experts read                                               if one number has to do

- It stays a straight line up to 655 experts. The curve that an earlier version of these replays used, dearer with every expert, is wrong; `replay/bent.txt` keeps its figures and nothing rests on them.
- The 0.77 is loose: half of the steps read 71 to 77 experts ahead. Below 200 experts a fit of the same steps gives 47.5 + 1.39 + 1.03.
- For steps of few rows the older formula stays the better one: 47.4 ms + 7.6 a row + 1.12 an expert + 0.47 a layer with all experts in memory.

**Tokens a second against 0.20**, mean of three orders of the recorded questions and its standard error, in the pool of rounds four to six with 5,609 slots. "former" is the fit that this branch replaces, "hold" is `exp/2026-12-29-hold-last-step-for-candidate-91`,
"16 / 0.25" is 0.20 up to 16 rows and 0.25 from there on.

| | former | 0.25 | 0.30 | 12 / 0.25 | 12 / 0.30 | 16 / 0.25 | 20 / 0.30 | hold | former + hold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eight, code | +0.81 ±0.34 | -0.34 ±0.13 | +0.67 ±0.27 | +0.91 ±0.25 | -0.46 ±0.48 | +0.68 ±0.06 | +1.76 ±0.38 | +2.36 ±0.39 | +2.57 ±0.36 |
| Eight, prose | +0.05 ±0.15 | +0.15 ±0.26 | +0.11 ±0.34 | +0.34 ±0.14 | +0.32 ±0.42 | +0.12 ±0.24 | -0.18 ±0.40 | 0.00 | +0.08 ±0.38 |
| Four, code | -0.81 ±0.48 | -0.11 ±0.58 | | -0.01 ±0.73 | +0.23 ±0.64 | | | | |
| Four, prose | -1.94 ±0.07 | -0.36 ±0.46 | | +0.45 ±0.26 | +0.26 ±0.17 | | | | |
| Two, code | -3.14 ±0.25 | | | 0.00 | | | | | |
| Two, prose | -2.95 ±0.41 | | | 0.00 | | | | | |
| One, code | -2.31 ±0.32 | | | | | | | | |
| One, prose | -1.98 ±0.18 | | | | | | | | |
| Two copies | +10.60 ±0.37 | 0.00 | | +9.60 ±0.25 | | +7.24 ±0.06 | +9.57 ±0.10 | +15.69 ±0.10 | |
| Four copies | -1.60 ±0.25 | | | | | -0.27 ±0.10 | -4.08 ±0.08 | +0.69 ±0.06 | |

- **No price for wide steps wins everywhere.** The best with eight of code, 20 / 0.30, loses 4% with four copies. The others gain less than 1% with eight of code and nothing that stands out of the spread elsewhere.
- **What they gain is not the price.** They keep steps below 28 rows, where the pool does not yet evict what the next step needs. The hold removes that cause and gains more; with it the former price adds 0.2 points, less than the spread.
- **The replay's gain with the hold is an upper value.** Most of it comes from steps that read 500 experts and more. In the engine 5 of 104 steps of eight code requests were that wide, in the replay 16% (former price) and 23% (0.20). At equal reads a step both evict about the same.
  With the engine's share of wide steps, eight of code gain about 1%.
- **0.15 with one request:** prose +0.94 ±0.08, code -0.11 ±0.06. The last draft is right less often in the engine than in the replay (above), which takes that back.

The scripts stand on those in `experiments/2026-12-28-draft-price-boots/replay` (`exp/2026-12-29-eviction-boots`) and on recordings that are not in the repository: `replay/measured3.py` makes the table (`PACE=line`), `replay/look.py` prints it
(`replay/line.txt`), `evict2.py`, `own_r.py` and `order_r.py` count evictions as the engine's recorder does, and `lim64.py` shows what a wrong limit for prompt steps does to four copies (+11.6% for the hold instead of +0.7%).

## Cluster shapes

One Spark only, with experts on the drive. Two Sparks keep their fixed price, three and four have no reads in a step; for all of them the code path and the profiles are unchanged. If two Sparks get a price of their own, the same question decides it:
what does an added draft read, not an average row.
