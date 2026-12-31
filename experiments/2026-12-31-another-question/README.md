# Another question about a cached text goes on where the questions part

Status: measured on `tp4-ring`, stock kernel with 4 KiB pages and no memory saver. First token of another question 7 to 55% sooner, no answer changed by it.

Base: `180101ae` (candidate-92 r7); `model/saved_ends.py` is the same at `f262e810`, which this branch starts from. The one variable: how far below a prompt's end another prompt may continue, 4 rows (`END_SLACK`) before, 132 now (`END_SLACK` and a replay).

## The problem

A long text is cached and a second question about it comes. The two prompts part where the first question began, which is more than 4 rows below the first prompt's end. So the request goes back to a whole block of 256, or further, to have its own 128 replay rows. The rows between are in memory already.

## The change

All in `model/saved_ends.py`:

- **`_save_prompt`** keeps the blocks for a start up to 132 rows below a prompt's end. An answer's end keeps 4, as before.
- **`_first_row`**: no decoder row lies below the replay's first one, so an end neither needs nor keeps blocks there.
- **`find`** takes the end that reaches furthest. An end may now be filed under one whole block less than another and still reach further.
- **`find`** takes another question's decoder rows only if both replays begin at the same row, which means prompts of equal length. Any other question goes on from its own replay's first row, or from where the texts part if that is earlier.

No switch. No kernel, no arithmetic and no configuration changes.

## Why the decoder rows are not always taken

Without the last rule a longer question would start later still, but on decoder rows that began at the other prompt's floor. One prompt, a text of 1,000 tokens and a question of 110, after different first questions (simulated):

| First question, tokens | Without the rule: starts at, its decoder rows see back to | With the rule |
|---:|---:|---:|
| none (cold) | 0, **982** | 0, **982** |
| 20 | 1000, 892 | 982, **982** |
| 60 | 1000, 932 | 982, **982** |
| 109 | 1000, 981 | 982, **982** |
| 110 | 1000, **982** | 1000, **982** |

`2026-12-29-prompt-against-decode` shows that another floor can give another answer. The answer would then depend on which question came first. The price of the rule is in the third table. What next turns, forks in the last 4 tokens and whole blocks do today is unchanged.

## Rows computed (simulated)

Mean of 30 texts with 600 to 1,500 tokens. The random lengths are the same in all columns.

| Questions, tokens | Before | This change | Without the rule |
|---|---:|---:|---:|
| always 20 | 134 | **20** | 20 |
| always 40 | 155 | **41** | 41 |
| always 100 | 235 | **100** | 100 |
| any 10 to 120: second / third / 4th to 8th | 205 / 212 / 235 | **161 / 139 / 158** | 142 / 110 / 123 |
| any 100 to 300: second / third / 4th to 8th | 336 / 331 / 340 | **324 / 276 / 248** | 324 / 275 / 247 |

In 720 random chats and forks 112 prompts start later than before and none earlier. None has decoder rows of another floor than a cold prompt's that had not before.

## Where it still goes back

436 text lengths from 130 to 1,409, second question of the same length (simulated):

| Case | Lengths | Why |
|---|---:|---|
| up to 128 tokens | 0 of 436 | |
| 132 tokens | 218 | the texts part at the lowest kept row. If that is odd, the start is one row lower (`ROW_PAIR`) and no longer kept |
| 133 tokens and more | 436 | below the lowest kept row |
| the first prompt's last chunk began inside its question, and the chunk before it was back when that one was planned (chunks of 512; questions of 12 / 60 / 128) | 12 / 44 / 89 | the window has moved on to the chunk's first row. With that chunk still in flight: 0 |

A question more than 4 tokens shorter than all before it also goes back once: its own replay begins below the rows that were kept. The next of its length does not.

**With another drafter group.** The `Engine` of `test_saved_ends.py` gives the drafter a `DFlashSlidingWindowManager`. In the image, a text of 300 tokens with questions of 120 did not start at 300 there. The likely cause is that this manager gives a chunk no drafter's blocks below its last window, so the first prompt's end lacks one that a start at 300 reads. On the stand-in this makes the same case the first to fail, with every distance tried from 127 to 147 rows. From 137 rows on 5 of 44 cases start further back: 300 with 120 and 128, and 895 with 30, 120 and 128. So it is not only short texts. It is not proven: no variant of the stand-in also passed all the other tests, as the image does. The served model is not concerned. Its drafter's windows are `CEDWindowManager`'s (`model/attention.py`), which need no row below the replay's first one, and with those groups 0 of 44 cases start elsewhere (simulated, chunks of 512 and 8,192).

## Measured with the earlier form

Same slack, **without** the rule for decoder rows. candidate-92 r7, `tp4-ring`, stock kernel with 4 KiB pages, no memory saver. First token in ms. The two values are two starts; candidate-92 has one value. Whether the questions had equal lengths is not recorded, and if they had not, this change gains less.

| Cached text | Question | candidate-92 | Earlier form | Rows computed |
|---|---|---:|---:|---:|
| 8K | second | 151 | 114 / 114 | 161 → 12 |
| 8K | third | 149 | 71 / 72 | |
| 32K | second | 130 | 114 / 112 | 119 → 12 |
| 32K | third | 128 | 71 / 70 | |
| 128K | second | 174 | 139 / 136 | 124 → 12 |
| 128K | third | 174 | 94 / 95 | |

Why the second question takes about 43 ms more than the third has not been looked into. In the image, `test_a_chat_goes_on_after_an_image` failed with that form: it started at the new image, up to 12 rows after the answer's end, where the test expects the answer's end. That start was right (the texts are equal up to the image, and every row read was the chat's own; simulated). With the rule, the start is the answer's end again and the test passes unchanged.

## Measured with this form

candidate-92 r7, `tp4-ring`, the changed `saved_ends.py` mounted over the image's, stock kernel with 4 KiB pages, no memory saver.

**Questions of equal length** (12 rows to compute after a hit), first token in ms, median. Two starts each, the same client, new texts in every start:

| Cached text | Question | Base | This change |
|---|---|---:|---:|
| 8K (24 texts) | second / third | 138 / 136, 150 / 150 | 111 / 71, 115 / 71 |
| 32K (9 texts) | second / third | 153 / 153, 149 / 147 | 112 / 69, 111 / 71 |
| 128K (3 texts) | second / third | 175 / 171, 170 / 167 | 137 / 93, 141 / 96 |

The 24 answers about 8K texts were the same as cold ones in all four starts.

**Questions of other lengths** (`ask.py --lengths 2048,8192,32768 --texts 4`, the same prompts in both), one start each, second and later questions, median ms and mean rows computed:

| Text | Questions, tokens | Base | This change | Rows |
|---|---|---:|---:|---:|
| 2K | always 40 | 169 | 104 | 143 → 41 |
| 2K | always 100 | 177 | 137 | 203 → 101 |
| 2K | 20, 60, 100, 100 | 182 | 158 | 189 → 111 |
| 2K | any 10 to 120 | 179 | 165 | 284 → 238 |
| 8K | always 40 | 166 | 100 | 143 → 41 |
| 8K | always 100 | 188 | 155 | 203 → 101 |
| 8K | 20, 60, 100, 100 | 183 | 158 | 189 → 111 |
| 8K | any 10 to 120 | 196 | 168 | 233 → 150 |
| 32K | always 40 | 174 | 101 | 143 → 41 |
| 32K | always 100 | 190 | 155 | 203 → 101 |
| 32K | 20, 60, 100, 100 | 183 | 161 | 189 → 111 |
| 32K | any 10 to 120 | 193 | 172 | 630 → 554 |

**Answers against cold ones, in the same run.** 228 questions each. On the base 11 answers differ from the cold one, alone or beside others; with this change 10 differ, all of them among those 11. All 11 belong to texts of an odd length (2,049, 2,125, 8,193 and 32,769 tokens). So the change adds none, but **the base has a difference there that this change does not mend**. Its cause was not looked for. `results/ask-*.txt` lists the cases.

| What else | Result |
|---|---|
| Unit tests in the image, base with the new tests | the new and changed ones fail, as they must |
| Unit tests in the image, this change | 1,842 pass, 55 fail |
| Unit tests in the image, base | 1,838 pass, the same 55 fail: they load small models that are not on the machine |
| `check.py --deep` of `2026-12-24-saved-prompt-end` | 0 wrong at 26 lengths from 64 to 131,073 tokens, in every class (repeat, near, short, next, crowd) (one start) |
| The repository's tests, `python3 -B -m unittest discover -s tests` | 1,400 run with and without the change, the same 2 do not pass |
| Writing, T=0, 1 / 16 streams, tok/s, two starts each: prose | base 105 / 281, 105 / 280; change 105 / 281, 105 / 282 |
| new code | base 139 / 431, 139 / 430; change 139 / 432, 140 / 430 |
| tool-call edits | base 150 / 432, 150 / 429; change 150 / 435, 150 / 433 |

## What it costs

- **Memory** (simulated blocks): a prompt's end keeps one block more in an encoder window and in the drafter's group, and one more in each dense group when its lowest start falls below the last whole block, about every second length. Nothing is pinned, but these blocks wait at the end of the eviction queue and go to the drive with the end. The bytes were not measured.
- **Lookup** (x86, stand-in, 120 ends): 1.9 to 2.1 ms before and 2.1 to 2.4 ms now for a hit; 0.69 and 0.70 ms before, 0.70 and 1.29 ms now for a miss at 131,072 tokens. The later runs shared the machine with others. Not measured on a Spark by itself.

## Runs, all of them

The simulation runs this package's `saved_ends.py`, `ced_cache.py` and `shared_window.py` and the `Engine` of `test_saved_ends.py` on a stand-in for vLLM's cache manager, written from how the package calls it. It is no proof for the real manager. "Before" is the new file with the old slack and the old rule.

| Run | Command | Result |
|---|---|---|
| 1 | tests | 30 of 31 in `test_saved_ends.py`: after a longer question the next of its length did not go on where the two part. Its end asked for decoder blocks below its floor. `_first_row` is the repair |
| 2 | survey | mixed lengths and random chats stopped at a missing drafter's row, before and after the change alike |
| 3 | both again | `test_saved_ends.py` 31 of 31, `test_shared_window.py` 50 of 50, `test_ends_on_drive.py` 27 of 28. The one failure is a class the stand-in lacks, and fails before the change too. 6 tests need the real vLLM or a drive and did not run |

| 4 | the benchmark's client on a fake server | finds all 12 falsified answers, and none where there is none |
| 5 | the case (300, 120), with guesses about the drafter's group | above, "With another drafter group" |

After run 5 `test_another_question_of_the_same_length` moved from `test_saved_ends.py` to `test_shared_window.py`, onto the served model's groups. Its 44 cases and what it expects are the same, and it passes in the image. `saved_ends.py` did not change after run 3.

The drafter's row: in run 3, 3 of 1,920 requests asked for a row of the drafter's window that no request had written, before the change and with it alike. It may be the stand-in's. It is not part of this change.

## Not tested

- 64 KiB pages and the memory saver: the measurements above are from 4 KiB pages without it.
- Shapes other than `tp4-ring`.
- The hit rate when memory is short, and ends read back from the drive in this form.

## Reproduce

```bash
python3 -m pytest packages/spark_ds41/tests/v1/core/test_saved_ends.py \
  packages/spark_ds41/tests/v1/core/test_shared_window.py \
  packages/spark_ds41/tests/v1/core/test_ends_on_drive.py
```

New: `test_another_question_of_the_same_length`, `test_another_question_of_another_length`, `test_the_end_that_reaches_furthest_is_taken`. Changed: `test_a_turn_that_reopens_the_answer_differently` expected a whole block for a cut 5 tokens below the end. It now expects the prompt's own replay, and a whole block for a cut below the 132 rows. `test_ends_keep_the_rows_below_them` has two cuts more.
