# Does a word's row depend on whether it was decoded or part of the prompt?

**Status: cause found in the source, repair and tests written, nothing run yet.**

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
- `test_a_continued_request_sees_its_whole_window` and an addition to `test_multiturn_post_decode_prefix_extension`: the
  bounds, and what the scheduler tells the workers. Neither needs a GPU.
- `turns.py URL OUT.json`: the same question to a running engine. One conversation is continued from six starting points and
  computed cold twice. All six must agree to the last bit of every word's probability. The different answers are then read back
  with `prompt_logprobs`, which computes every row through every layer as the checkpoint's own code does. That tells which side
  is nearer to it.

## What stays different

A conversation whose cached rows are gone is computed as DeepSeek serves a prompt, and may be answered in other words than the
continued one. To make both equal, one of them has to change: always replay 128 rows (a next turn gets slower again), or
replay from the first turn's start (more rows in 20 layers). Neither is done here. Ends that are saved on the drive with their decoder rows
(`2026-12-28-shared-kv-blocks`) avoid the difference where they are found.

A continued request that is preempted loses its rows too and is rebuilt from its own replay start.
