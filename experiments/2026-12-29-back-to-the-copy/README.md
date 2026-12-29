# Back to the copy after a changed spot

- **Status:** verified on real DSpark drafts recorded in the live `r20` engine (`dgx2`, `089189ffbb9`, 23 requests across `C=1`, `C=2`, and `C=4`). Ready to build in `tilelang_copy.py` (`exp/2026-12-29-back-to-the-copy-rules`) and measure in two-boot engine pairs.
- **Base:** `49f27a6e97b` (`exp/2026-12-27-copy-drafts-learn-edits`), whose replay and texts this uses. The rules of today are those of candidate-91.
- **One variable:** what a request drafts after its answer has left the text that it copies.
- **Nothing trains or changes the drafter, and no answer changes:** the model checks every draft as today.

## The question

One Spark writes 14.9 tokens a step while it repeats a file unchanged, and 7.3 while it repeats the same file with two parameters renamed. Of the 7.2 drafts a step in the second case 6.3 are right. So the drafts are good, but there are few of them. Why, and which rule gives more?

## What happens today

**1. The changed spots are close together.** The renamed file has 65 of them in 904 tokens, and half of the unchanged stretches between two are 7 tokens or shorter. The text with one word replaced has 18 in 761 tokens, with stretches of 2 to 203 tokens.

**2. A copy needs 16 equal tokens before it starts**, so after each changed spot the drafter works alone, 5 to 7 drafts a step, until 16 tokens stand again. With one word replaced that takes about three steps after each spot. In the renamed file the next change mostly comes first: about two thirds of its
steps have no copied draft at all, 59% in the text (`runs/lengths.txt`, mean of 30 draws, today's rules):

| Tokens since the last changed spot when a step begins | renamed file: steps | with a copy | drafts | tokens | text: steps | with a copy | drafts | tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 to 7 | 64 | 13% | 6.6 | 6.5 | 37 | 2% | 4.0 | 3.8 |
| 8 to 15 | 22 | 22% | 7.1 | 7.0 | 21 | 0% | 4.8 | 5.0 |
| 16 to 23 | 10 | 55% | 7.9 | 8.4 | 11 | 88% | 6.6 | 6.9 |
| 24 to 31 | 9 | 64% | 9.8 | 8.3 | 5 | 100% | 14.3 | 15.3 |
| 32 and more | 23 | 69% | 8.8 | 7.7 | 25 | 100% | 15.0 | 14.4 |

**3. What sets the length of a step** (share of the steps):

| | renamed file | text | file unchanged |
| --- | ---: | ---: | ---: |
| no copy: fewer than 16 equal tokens | **54%** | **59%** | 5% |
| no copy: the drafter expects more | 15% | 0 | 0 |
| a copy, cut by the price of a row | 17% | 3% | 2% |
| a copy, cut by the rows laid out one step earlier | 6% | 8% | 2% |
| a copy, cut by its start with 8 drafts | 6% | 0 | 0 |
| a copy of full length, 15 drafts | 3% | 30% | 91% |

The search is not the cause: it looks through the whole request, not only behind the last place. The slow growth is not either: 15 drafts at once give -0.1 to +0.8% on the renamed file, nothing on the text, and -5.6% on records in which one field changes each time.

`runs/edit-code-today.txt` is one answer step by step. The replay has 128 steps for the renamed file and 98 to 99 for the text; the engine had 122 to 125 and 98 to 101. Drafts checked at positions 1, 5, 6, 8, 10 and 15: 128, 126, 95, 31, 21, 3 against 124, 112, 81, 39, 22, 1 recorded.

## Is the old place still right?

`table.py`, real and constructed texts, no drafter in it: at each token without a match of 16, the place within 32 tokens of the old one that agrees best with the last 8 tokens. How often the source's next token is right, and how many are right in a row (at most 15), up to 16 tokens after the copy ended:

| Equal tokens before it | 0 | 1 | 2 | 3 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| whole files, real commits | 11%, 0.7 | 22%, 1.7 | 75%, 6.9 | **89%, 8.2** | 85%, 8.8 | 98%, 12.4 |
| edit calls, real commits | 4%, 0.2 | 22%, 1.3 | 56%, 4.9 | **88%, 7.8** | 82%, 8.4 | 98%, 11.8 |
| rename, constructed | 1%, 0 | 81%, 10.5 | 96%, 12.7 | **99%, 13.0** | 99%, 12.9 | 98%, 12.9 |
| our own tool calls | 15%, 0.8 | 64%, 3.2 | 69%, 4.0 | **90%, 4.9** | 97%, 4.5 | 95%, 8.9 |
| our own thinking | 6%, 0.1 | 24%, 0.6 | 53%, 1.7 | 54%, 2.1 | 67%, 2.8 | 72%, 3.7 |

Three equal tokens are enough in text that is being rewritten, 16 are not needed there. In thinking they are not.

## Rules

- **The old place:** after a copy has ended, a cursor stays beside it and moves on with the answer. Each step looks for the place within 32 tokens of it that agrees best with the last 8 tokens. From 3 equal tokens on, the source is a candidate, for 64 tokens after the last match of 16, and only while 60% of
  the last 32 tokens agreed with the cursor. Its chance is counted per number of equal tokens. It is used if it promises more tokens for the time than the drafter's block. Rows are laid out for it one step earlier from 5 equal tokens on.
- **The drafter at a change:** up to 32 tokens after a changed spot, where the drafter's token differs from the source's, the likelier of the two goes in (the drafter's from odds of 3 to 1), and the copy goes on behind it.
- **Replaced words:** when one token of the source was replaced by one other between equal tokens, the pair is kept for this request. The next time the source has that token, the copy has the new one, with a chance counted from how often the pair held.

One Spark, one request; tokens for the time against today, in %. Three fits of the modelled drafter, `runs/four-a.txt`, `-b`, `-c`:

| | renamed file | text, one word replaced | copies unchanged |
| --- | ---: | ---: | ---: |
| a copy from 8 equal tokens instead of 16 | -0.5 to -0.2 | -0.5 to +0.3 | 0 |
| the old place, from 3 equal tokens | -0.6 to -0.3 | +1.4 to +3.0 | 0 |
| the old place, and the drafter at a change | +2.5 to +3.8 | +2.0 to +3.1 | 0 |
| copies of 16 with replaced words | +4.2 to +4.6 | +4.1 to +4.8 | 0 |
| copies of 16 with replaced words, and the drafter at a change | +7.4 to +8.7 | +4.1 to +4.7 | 0 |
| **all three** | **+11.4 to +11.7** | **+13.8 to +16.5** | **0** |
| all three, up to 24 drafts | +11.0 to +11.2 | +13.6 to +15.9 | +4.3 to +4.8 |
| today's rules, up to 24 drafts | -0.6 to -0.4 | -2.3 to -1.8 | +3.9 to +4.7 |

With the measured 36.8 and 35.5 tokens/s of these two answers, all three rules give about **41 tokens/s in both**. The steps fall by 27% and 32%, but they hold more rows, so the time falls by less.

If a wrong draft of the drafter is always the source's old word (`SAME=1`), the first fit gives +11.4 and +15.6%: the same.

## What it costs where nothing is copied

All three rules, tokens for the time against today:

| | % |
| --- | ---: |
| whole files, real commits | +0.1 |
| edit calls, real commits | +0.2 |
| rename, constructed | +1.6 |
| one field in every record | +5.2 |
| table to JSON | +0.2 |
| our own replies, tool use: answers, thinking, calls | 0.0, 0.0, +0.1 |
| our own replies, plain code | 0.0 |
| our own prose and structured text | exactly 0: never a match of 16 |

| Single answers | number | at least 1% faster | at least 1% slower | worst |
| --- | ---: | ---: | ---: | ---: |
| constructed edits | 222 | 46 | 10 | -4.3% |
| our own replies with tools | 1,276 | 19 | 12 | -4.9% |
| our own small programs | 326 | 4 | 1 | -3.3% |
| our own plain code | 15 | 0 | 0 | -0.7% |

- **No group loses, single answers do.** The narrower rule, replaced words and the drafter at a change inside copies of 16 only, has fewer of them: 4 of 1,276 slower, worst -3.8%, and it gains less.
- Without the 60% condition tool calls lose 0.3% and thinking 0.2%, from rows that were laid out and not used.
- Up to 24 drafts give +4.0% on whole files from real commits and +3.5% on constructed renames, and -0.4 to +0.1% elsewhere but for the records with one field.

**The gain needs one change that repeats.** Real commits hardly gain, since their changes differ from spot to spot. That agrees with the record of 2026-12-27, which found nothing in our recorded replies and a large saving on constructed renames.

## Limits

- **The drafter is a model.** Its levels were fitted to the counters of the same two answers, so these answers are no independent check. The constructed edits and our own replies are: their levels come from other recordings.
- An earlier rule of this kind promised 0.4 to 1.9% fewer steps offline and saved 0 of 276 in the engine ([record](../2026-12-22-copy-resume-after-edit/README.md)): the real drafter was already sure after an edit. That rule only filled the drafter's own block of 5 to 7. This one makes the block longer, up to
  15, so it does not depend on the drafter being unsure. It still has to be shown on real drafts.
- **Chosen on these texts:** 3 equal tokens, 32 tokens around the cursor, 64 after the last match, 60%, odds of 3. The starting chances per number of equal tokens come from the constructed edits and our own replies together.
- The time of a step is 50 ms + 18.1 for each row on copied and edited text, 42 + 24.4 on other text, and 0.3 for a row laid out and not used. The first four come from measured steps, the last one is an assumption.
- Not computed: several requests, and two, three and four Sparks.

## Cost in the engine

No boot, so an estimate: the earlier rule searched 320 places on the GPU and took 2.9 us more a step for 32 requests. This one searches 65 and keeps a table of replaced words, under 1 KiB a request.

## Replay on the real drafter's recorded drafts (`dgx2`, 2026-12-29, `r20` `089189ffbb9`)

`experiments/2026-12-29-record-drafts` recorded `own_drafts` and `own_chances` at every step across 11 solo requests (`edit-code`, `edit-prose`, five non-repeating file/text edits, `edit blocks`, `copy-code`, and fresh `prose` and `code`), 4 requests at `C=2`, and 8 requests at `C=4` (`runs/real-drafts-summary.json`, `real_drafts.py`). Every SHA at `C=1`, `C=2`, and `C=4` matched bit-for-bit.

1. **Agreement of `today` with the live engine (`C=1`):** 10 of 11 requests match the engine's recorded step and row counts within 0 to 3 steps (`edit-prose` 98 vs 100 steps / 840 vs 837 rows, `types` 93 vs 91, `docstrings` 81 vs 82, `f-strings` 86 vs 84, `three changes` 106 vs 105, `past tense` 154 vs 151, `edit blocks` 117 vs 115, `copy-code` 62 vs 63, `prose` 135 vs 137 at 100% exact step starts, `code` 94 vs 94 at 96.8% exact step starts).
2. **Solo rules on real DSpark drafts (`%` speed vs `today`, and `%` of steps covered directly by exact or within-block real recorded DSpark drafts):**

| Rule | `edit-code` | `edit-prose` | `types` | `docstrings` | `f-strings` | `three changes` | `past tense` | `edit blocks` | `copy-code` | `prose` | `code` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `copies of 16 + words` | +4.7 (88%) | +3.3 (75%) | 0.0 | +0.1 | -1.3 | 0.0 | +2.2 (95%) | 0.0 | 0.0 | 0.0 | 0.0 |
| `copies of 16 + words + drafter` | **+12.4** (86%) | +3.3 (75%) | -0.1 | 0.0 | -0.3 | +1.3 | +4.7 (94%) | +0.5 | 0.0 | 0.0 | 0.0 |
| `all: old place, drafter, words` (`15` cap) | **+9.3** (77%) | **+10.2** (70%) | **+2.8** | **+1.3** | -1.5 | **+1.7** | **+8.5** (89%) | **+0.5** | **0.0** | **0.0** | **0.0** |
| `all, up to 24 drafts` (`24` cap) | **+12.4** (81%) | **+11.6** (79%) | **+3.3** | **+5.6** | **+1.9** | **+5.7** | **+7.0** (89%) | **+2.5** | **+4.5** | **0.0** | **0.0** |

3. **Concurrent requests under the engine's joint verification budget (`C=2` and `C=4`, price `0.20`/row, `0.14` above 16 rows, 32-row graph cap):**
   - `copies of 16 + words + drafter`: **`+4.21%` at `C=2`** (`184 -> 160` steps, `4,033 -> 3,916` rows) and **`+1.07%` at `C=4`** (`279 -> 271` steps, `8,223 -> 8,150` rows).
   - `all: old place, drafter, words` (`15` cap): **`+5.76%` at `C=2`** (`184 -> 139` steps, `4,033 -> 3,910` rows) and **`+0.57%` at `C=4`** (`279 -> 269` steps, `8,223 -> 8,200` rows).
   - `all, up to 24 drafts`: **`+4.89%` at `C=2`** (`184 -> 136` steps, `4,033 -> 3,954` rows) and **`+0.63%` at `C=4`** (`279 -> 263` steps, `8,223 -> 8,211` rows).
4. **Resampling check on modelled losers (`runs/losers-edits.txt`, `runs/losers-ours.txt`):** On 222 constructed edits, re-running the 3 answers that lost `> 1%` in 6 draws over 60 new draws brought all 3 back to `-0.40 .. -0.08%` (`0` lose beyond 1%, `26` gain beyond 1%).

## Next

Implement the three rules on `exp/2026-12-29-back-to-the-copy-rules` (`tilelang_copy.py` and `copy_drafts.py`, one commit per part), pass GPU unit tests, and measure two counted starts with and without on one Spark.

## Files

- `run.sh`: every run of this record, CPU only. `four.py`: the four requests and their answers, checked against the recorded sums. `bpe.py`: the model's tokenizer without its library; its token counts equal the recorded ones.
- `back.py`: the rules. `show.py`: one answer step by step, and what sets the length of its steps. `table.py`: how often the old place is right.
