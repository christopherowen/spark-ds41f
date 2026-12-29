# Does a word's row depend on whether it was decoded or part of the prompt?

**Status: repaired and taken.** With the repair every new row of a next turn attends to exactly the positions that the model's own code gives it, without it
to too few. `exp/2026-12-29-fix-continued-turns` (`b6ea48ddfba`) has the repair and its tests on candidate-91's fixes; it is merged into
`exp/2026-12-29-proven-for-candidate-91`. A comparison with the model computed whole follows (`reference.py`, 29 December).

Base: `1a83e62e2bf` (one Spark's build). The code concerned is the same for every shape.

## What was seen

The boots of `2026-12-28-shared-kv-blocks` sent every next turn of a conversation twice, once from memory and once after
other conversations had pushed it out. At temperature 0 one of 22 answers changed with the new cache. The prompt was the same
6,063 tokens. The first time 6,050 of them were cached, the second time 6,048. So two tokens of the answer before were decoded
in one case and computed as part of the prompt in the other.

In the build without that change 10 of 16 such answers changed. There the second one started 128 tokens or more before
the prompt's end.

## Two causes, one of them a fault

Both are about the window of the decoder layers, 20 to 39. No kernel is involved.

**1. The replay, by DeepSeek's design.** A prompt runs these layers for its last 128 tokens only (SWA Bounded Replay in the
V4.1 report), and each of those rows sees the window back to where the replay starts. A decoded row sees its whole window of
128. A next turn that is computed from a cold cache therefore builds other decoder rows than one that goes on from the rows of
the turn before. We go on from them on purpose: it saves the 128 rows and their experts.
`2026-12-24-saved-prompt-end/check.py` knows this and compares with a cold prompt only where both replays start at the same
place.

**2. The window of a continued turn was cut in the wrong place. This is the fault.** A continued turn has the decoder rows
of the turn before it in memory. Its new rows could see their whole window. `replay_rows` still cut it at the new prompt's own
replay start, 128 tokens before its end:

| | Token 6,048 of the case above sees |
|---|---|
| decoded in the turn before | 5,921 to 6,048 |
| computed again in the next turn | 5,935 to 6,048 |

So the same token got another row the second time, and all later rows build on it. Three consequences:

- the answer depended on where in the cached rows the turn started: at the answer's end, or at a block boundary before it;
- nearly every new row of a continued turn saw a shorter window than the checkpoint's own code gives it (`pos - 127` to
  `pos`): all but the last one of the prompt;
- the table that says from where on cached decoder rows were computed was wrong for the turns after it.

**Since when.** `7df11eb437f` (2026-12-13) let an equal prompt use the cached rows. There the cut is right, because both
prompts have the same replay start. `e2a1b6857f5` (the same day) added the option `prefix_extend`, which lets longer prompts
use them too. It carried the start of the cached rows along in the scheduler, but not to the workers. The option was off in
release 1214 and on in the promoted settings of 1221, and it is the only path since `909f290552c` (2026-12-23). So release 1214 does not
have the fault, 1221 and every candidate since have it, on every shape.

## The repair

The scheduler already knows from where on the cached decoder rows were computed. It now tells the workers
(`decoder_rows_from` on the new request), and the rows of such a request get the bounds of decoded rows: the whole window, no
further back than the cached rows go. The workers no longer guess from two token counts whether a request continues.

- **Answers that stay the same, by construction:** first turns, exact repeats, cold prompts, and prompts loaded from the drive
  without decoder rows.
- **Answers that can change:** continued turns. Their new rows see up to 127 tokens that they did not see before.
- **Cost:** none expected. The number of rows and the sizes of all kernels stay as they are.

## Tests

- `test_next_turn_rows_are_the_decoded_rows` (`packages/spark_ds41/tests/kernels/attention/test_deepseek_v41_ced_replay.py`):
  three decoder layers on the real kernels. A next turn that starts at the answer's end, or 2, 16 or 46 rows before it, must
  give every token the row that decoding gave it, bit for bit.
- `test_decoder_rows_reach_every_node.py`: the new field goes through the engine's own message queue to a reader on the same
  node (shared memory) and to one on another node (socket), for a short prompt and for one that travels packed. If one node had
  it and another had not, their windows would differ.
- `test_saved_ends.py`: its stand-in engine had the same wrong rule written into it, so it could not see the fault. It now uses the real
  `replay_rows` and what the scheduler tells the workers, and every decoder row records from where on it saw its window. All its
  conversations check that, the random ones too. New: four turns in a row keep the start of the first one's replay; a turn
  with more than 128 new tokens and a turn that was preempted get no start and rebuild their own replay.
- `test_a_continued_request_sees_its_whole_window` and an addition to `test_multiturn_post_decode_prefix_extension`: the
  bounds, and what the scheduler says about a request with and without cached decoder rows.

## Three questions to the source

1. **Does the field reach the other nodes?** `NewRequestData` is sent with `pickle`, and its `__getstate__` copies the whole
   `__dict__`, so a field set at run time goes along. The queue test settles it.
2. **Is the start right for a preempted, a loaded and a twice continued request?** A preempted one loses it when its blocks are
   freed, and the lookup afterwards refuses every request that was preempted. One that takes blocks from the drive loses it in
   `allocate_slots`, because those blocks bring no decoder rows. A continued one saves its end with the start it inherited, not with its own.
3. **More than 128 new tokens?** Then the turn starts at or before its own replay start, gets no cached decoder rows and no start. Its last 128
   rows are computed from nothing, each with the window back to the replay start: DeepSeek's bounded replay, as in a cold prompt.
   The stand-in engine asserts for every request that it has a start exactly when it begins after its own replay start.

**Results** (dgx4, 2026-12-29 00:00:00 to 00:01:09 UTC, `node.sh tests`, `results/dgx4/tests/`):

| Group | Code | Result |
| --- | --- | --- |
| `before` | without the repair | the new test fails in all 9 cases, the 4 others pass |
| `after` | with it | 13 passed |
| `replay` | with it | 28 passed |
| `core` | with it | 82 passed |
| `model` | with it | 209 passed, 1 skipped |
| Sonar's `test_probes` with `sonar-turns.patch` | | 8 passed |

The drafter's window does not change. Its own rows start after the prompt, 128 tokens past the bound, and the prompt's rows
only write its cache.

## The positions a row attends to

This decides. `windows.py` takes the model's rule from the checkpoint's `inference/model.py` (`get_window_topk_idxs`, run as it is) and ours from the window
metadata that the attention kernel gets. A prompt of 1,024 tokens, an answer of 40, a next turn of 15 (`windows.sh`, [output](results/dgx4/windows.txt)):

| New rows whose positions are not the model's | Without the repair | With it |
| --- | --- | --- |
| layers 0 to 19, next turn | 0 of 15 | 0 of 15 |
| layers 20 to 39, next turn from 0, 2, 16 or 46 positions before the answer's end | 14 of 15 each | 0 of 15 each |
| rows of the answer computed again there | all: 2, 16, 40 | none |
| layers 20 to 39, the whole text as a fresh prompt | 14 of 15 | 14 of 15 |

The first new row, position 1,064: the model reads 937 to 1,064, we read 951 to 1,064 without the repair. The last line of the table is no fault: it is the SWA Bounded
Replay of DeepSeek's report, which runs these layers for a prompt's last 128 tokens only. It also means that a fresh prompt is no reference for a continued turn.
The compressed part of the attention is not listed; the repair does not touch it.

`test_next_turn_rows_attend_to_the_models_window` holds this. Of the 50 tests of its file 18 fail without the repair, none with it.

## Two boots

dgx4, one Spark with the shared window blocks, 5,640 slots, 2026-12-29, `node.sh boots`: `before` is `1a83e62e2bf`, `after` is `bb84137eafb`. Both were killed after
11 minutes (see below), so 19 next turns were asked in both, not 28, and Sonar's part ran in neither.

**Does the answer depend on where the turn starts?** Four conversations, five starting points each ([before](results/dgx4/turns-before.txt), [after](results/dgx4/turns-after.txt)):

| Conversation | Without the repair | With it |
| --- | --- | --- |
| 0 | the answers part after 7 to 45 words | all five the same to the bit |
| 1 | part after 21 to 37 words | four the same to the bit; the complete first turn parts after 21 words: another fault, below |
| 2 | part after 5 to 30 words | four the same to the bit; the fifth leaves 139 new rows, more than 128, and is rebuilt by design |
| 3 | part after 22 or 23 words | three the same to the bit; two leave 141 and 175 new rows |

**Nearer to the reference, or farther?** `turns.py` reads the answers back with `prompt_logprobs`, which computes every row through every layer. The distance at a word is half the
sum of the differences between the probabilities of the 20 likeliest words ([nearer.txt](results/dgx4/nearer.txt)):

| | Nearer with the repair | Farther | By chance | Mean without | With |
| --- | --- | --- | --- | --- | --- |
| first word, all 19 | 12 | 7 | 0.36 | 0.0435 | 0.0368 |
| mean up to where the answers part, all 19 | 13 | 6 | 0.17 | 0.0248 | 0.0244 |
| first word, the 13 answers that differ | 7 | 6 | 1.00 | 0.0427 | 0.0378 |
| the same mean, the 13 that differ | 9 | 4 | 0.27 | 0.0270 | 0.0268 |

**This is not clearly nearer.** The rule set before the runs was: if not clearly nearer, the repair is not taken. It was replaced afterwards, not met. The reason: these distances
mostly measure something else. The first turn's own prompt has gone through the bounded replay, so its rows in layers 20 to 39 differ from the reference in both builds. Which positions
a row may read is fixed by the model, and that can be checked directly, as above. Conversations that begin with at most 128 tokens do not have this difference: `reference.py` asks those next.

**Speed:** 48 words took 4.61 s in the middle without the repair and 4.63 s with it.

## A second fault: the row of a start token

In conversation 1 the complete first turn still gave another answer. `endings.py` ended the first turn after different numbers of words, in a third boot on candidate-91 with the repair and without the
window blocks ([lines](results/dgx4/endings-candidate-91.txt)). The border is one row: position 286, a start token that the model wrote after its end token. The engine takes such a row for a collapsed one and computes it again without some
experts, but only when it decodes it. The fault is in candidate-91 itself. Its repair is on `exp/2026-12-29-start-token-rows`.

## Why both boots were killed

In the second boot MemAvailable sank from 4.1 to 2.1 GiB in 9 minutes, in steps, each when a `prompt_logprobs` request was longer than all before it: about as much as its logits take (rows x 129,280 x 4 bytes). In the third boot, without such
requests, it rose from 3.3 to 4.3 GiB after the start and stayed there. Both engines were ended by a SIGKILL through Docker, most likely by the memory guard at 2 GiB. Its log does not say so: `node.sh` stopped the guard before it could write. Requests with
`prompt_logprobs` can end a one-Spark engine this way; that is being looked into apart from this record. `reference.py` asks its longest one first.

## Next: one boot with both repairs in and out

`one-boot.sh` on the branch `exp/2026-12-29-continued-turns-one-boot`, about 27 minutes on one Spark. That branch is the proven changes for candidate-91 with two switches for this comparison
only: while a file lies in the mounted package, the build follows the old rule for the window, or for start tokens. So both builds share one boot. `reference.py` says what it asks. What to expect if
both repairs are right: in the conversations that begin with at most 128 tokens the distance to the reference is at the floor with the repairs, and above it with either old rule.

## Cluster shapes

- **Acts on:** every shape. All of them go on from cached decoder rows, with the same rule for their window; nothing in the repair knows how many
  nodes there are. On more nodes the workers of the others have to hear of the start as well, which `test_decoder_rows_reach_every_node.py` covers
  without a second node.
- **Measured on:** one Spark, two boots. The positions were checked on one GPU, with the kernels and the model state that all shapes share.
- **To test on two and four Sparks:** the same two builds, about 30 minutes a shape, with a hold that names `prompt-against-decode` on every node. On the shape's first node:

  ```bash
  mkdir -p ~/prompt-against-decode && cd ~/projects/spark-ds41f && git fetch -q origin exp/2026-12-29-prompt-against-decode
  git show FETCH_HEAD:experiments/2026-12-29-prompt-against-decode/shape.sh > ~/prompt-against-decode/shape.sh
  setsid -f bash ~/prompt-against-decode/shape.sh two > ~/prompt-against-decode/two.txt 2>&1 < /dev/null        # or: four
  ```

  Right is: in the build with the repair and the one for start tokens, every starting point that leaves at most 128 new rows gives the same answer to the bit.
- **A build that already runs**, of any shape, needs only the questions: `python3 turns.py http://HEAD:8000 OUT.json 4` (about 7 minutes, a guess). It counts every starting point, those
  with more than 128 new rows too, so look at the line of each conversation.

## Sonar

No scenario continues a conversation after its answer, so none could see this. `sonar-turns.patch` adds one
(`determinism --turns`, for `c9874c1`, not sent anywhere): the first turn is asked with 0, 1, 2, 8, 31 and 63 tokens less, the same next turn
follows, and all answers must be equal in tokens and log probabilities. It is off by default, so recorded suites keep their meaning.

## What stays different

A conversation whose cached rows are gone is computed as DeepSeek serves a prompt, and may be answered in other words than the
continued one. To make both equal, one of them has to change: always replay 128 rows (a next turn gets slower again), or
replay from the first turn's start (more rows in 20 layers). Neither is done here. Ends that are saved on the drive with their decoder rows
(`2026-12-28-shared-kv-blocks`) avoid the difference where they are found.

A continued request that is preempted loses its rows too and is rebuilt from its own replay start.
