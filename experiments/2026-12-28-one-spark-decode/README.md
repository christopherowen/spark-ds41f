# One Spark: the decode gains of 2026-12-28 in one build

- **Date:** 2026-12-28
- **Status:** done; both steps go out (branch `exp/2026-12-28-one-spark-gains`)
- **Base commit:** `3110838d417` (candidate-91 r10), shape `tp1` with 4 KiB pages
- **One variable a step:** `packages/spark_ds41` of the commits in `steps.txt`; the image, the profile and the prompts stay the same.

## What is in it

| Step | Commit | What changes | Measured alone, one request |
|---|---|---|---:|
| `read` | `734dfadaa6c` | The experts in memory start before the rest of a layer's reads. Experts of the next layer are read ahead with better guesses, sent while the CPU waits (`2026-12-28-send-guesses-well`) | +5.7%, +5.7% on r10 |
| `first` | `6f301d7ea5b` | The first read of a missing expert leaves before its slot is chosen (second step of `2026-12-28-start-kernels-before-reads`) | +1.9%, +2.2% on its first step |
| `keep` | `9e6aa4fc667` | The experts of rejected drafts keep their place in memory (first step of `2026-12-28-better-draft-choice`) | +2.5% on r10, two boots |

All three save time in layers with a missing expert, so the gains may not add up. This experiment measures what they give together.

## How the steps meet

- The wait for a layer's routes is marked in the stream before the guesses that have landed are collected (`mark_stream`, `wait_stream(marked=True)`).
  Collecting makes the stream wait for their copies, and the CPU must not wait for those.
- No guess is sent between the known routes and the layer's first read.
- The comparison of the last guess with the routes moves into `count_routes`, after the first kernels are launched and before the next guess.
- With `keep`, the record of the scores before a step is gone, and so is the copy of it that `first` made while the GPU computes the routes.
- The reader's ABI is 13: an image needs a newly built reader.

## Rule, written before the runs

Boots on one node in the order first, keep, r10, keep, first; 44 requests each at temperature 0: 16 alone, 16 in groups of four, 12 prompts up to 30,000 tokens.

- `first` goes out if both boots beat r10 with one request and with four, no first token is slower beyond the spread between equal boots, and all answers are r10's.
- `keep` goes out on top if both its boots beat both of `first` with one request and are not slower with four.
- The unit tests of the files that a step changes pass before it is booted, and all of `tests/kernels/moe` and `tests/v1/spec_decode` before it goes out.
  (First written as all of them before a boot; the first try was stopped at 12% after five minutes, because no test kernel was compiled on that node.)
- The drive's heat counters are kept with each boot. In one boot of `2026-12-28-send-guesses-well` the drive of spark-0016 fell to half its speed for two groups;
  that drive counts 14 times that it slowed itself down because of heat, 270 seconds in all, and those of spark-0013 and spark-0015 none.
  A boot in which the counter moves is kept, named and repeated.

## Tries without a result

- 19:10 UTC: all tests before the boots, stopped at 12% (above).
- 19:16 UTC: tests of the changed files passed (`first` 102, `keep` 101). No boot started, r10's included, because the profile named no node map: "distributed.master_addr must
  match the API head's management_ip". The profile names it now, and the script stops at a boot that does not start.
- 19:21 UTC: the same refusal. The node's main checkout has a `config/site.json` for the switched cluster, whose `master_addr` wins over a one-node map.
  The boots run from a checkout of their own now, `~/one-spark-decode-repo`, with a node map for that node alone (`config/nodes-tp1.local.json`).

## Runs

spark-0015, 2026-12-28 19:23 to 20:22 UTC, in the order of the columns' names below: first-1, keep-1, r10-1, keep-2, first-2. All boots are kept in `runs/`.

| | r10 | `first` | `keep` |
|---|---:|---:|---:|
| One request, tok/s after the first token | 18.840 | 20.129, 20.194 (+6.8%, +7.2%) | 20.608, 20.713 (+9.4%, +9.9%) |
| - prose | 17.162 | 18.323, 18.391 | 18.761, 18.834 |
| - code | 20.881 | 22.330, 22.389 | 22.859, 23.008 |
| Four requests, tok/s | 26.540 | 27.861, 27.922 (+5.0%, +5.2%) | 28.155, 28.075 (+6.1%, +5.8%) |
| GB read for 1,000 tokens, one request | 425.1 | 421.6, 420.5 | 404.3, 404.0 |
| First token, short prompts, s | 1.837 | 1.852, 1.848 | 1.835, 1.854 |
| First token, 400 to 3,500 tokens, s | 7.739 | 7.750, 7.739 | 7.704, 7.720 |
| First token, 30,000 tokens, s | 14.190 | 14.224, 14.175 | 14.203, 14.190 |
| Lowest free memory, GiB | 3.92 | 3.76, 3.89 | 3.88, 3.93 |

- **Answers:** all 40 the same in the five boots. The drive's heat counter stayed at 0.
- **r10 has one boot here.** Two earlier boots of r10 on this node the same day gave 19.065 and 19.155 with one request and 26.637 and 26.781 with four
  (`2026-12-28-start-kernels-before-reads`). Against all three, `keep` is 7.6 to 9.9% faster with one request and 4.8 to 6.1% with four.
- **The gains do not add up:** the read-ahead alone gave +5.7% on another node, and `first` adds little on top of it: about 1%, less than the difference between nodes. `keep` adds 2.5% to `first`, as it did to r10.
- **First token of short prompts:** 0.01 to 0.02 s later in three of the four boots, as much as two equal boots differ (1.835 and 1.854).

## Tests

- Before the boots: the files that the steps change, `first` 102 passed, `keep` 101.
- `9e6aa4fc667`, on spark-0013: 1,042 passed and 1 skipped (reader, guesses, slot pool, `v1/spec_decode`), and all of `tests/kernels/moe`, 435 passed and 1 skipped.
- `46ee1b2cb28`, the steps merged with candidate-91 r12, the 96-row kernels and the wait for the shared expert's rows: 1,438 passed, 2 skipped, 0 failed
  (all of `tests/kernels/moe` and `tests/v1/spec_decode`, the reader, guess and hotlist tests; r6's image with this package). It has not served yet.

## Conclusion

By the rule above both steps go out. One request on one Spark is 7.6 to 9.9% faster than with r10 and four are 4.8 to 6.1% faster, with the same answers.
Not measured: other shapes. `keep` also acts on two Sparks, where only a replay was made (`2026-12-28-better-draft-choice`).

## Commands

    bash experiments/2026-12-28-one-spark-decode/window.sh OUTDIR "NEXT HOLDER" "first-1 first" "keep-1 keep" "r10-1 r10" "keep-2 keep" "first-2 first"
    python3 experiments/2026-12-28-send-guesses-well/compare.py OUTDIR r10-1 first-1 first-2 keep-1 keep-2
