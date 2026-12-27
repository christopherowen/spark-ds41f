# Copy drafts that learn the edits they copy across

**Status: replayed offline; not built. Recommendation: drop.** Base commit: `01a738b523c`. Replay commit: `e44bb14a063`.

**One variable:** what a request drafts when its reply repeats earlier text with changes. Today the copy stops at a change. Here a cursor stays in the source, learns the change and drafts it again at the next place.

## Result

- On agent transcripts, learning edits saves **0.55% of the steps and 0.28% of the time**. It does so only with a guard; without one it saves 0.45% of the steps and loses 0.04% of the time.
- Most of that is not learning. A cursor that only finds its place again saves 0.50% and 0.24%.
- On the replies our own engine wrote it saves nothing: between 0.00% and -0.07% of the time in every class.
- Even with a gate that knows the outcome, this learner saves 2.4% of the steps and 2.2% of the time on agent transcripts.
- It pays on made-up edits that repeat one change many times: a rename saves 44% of the steps. None of our recorded replies does that.
- DSpark is simulated here, and we have no recorded file edits by our own engine. See [Limits](#limits).

## What was replayed

`replay.py` walks a finished reply and counts its verification steps. The text is fixed, as greedy text is: a drafter changes the number of steps and never the text.

Today's rules come from `sampling/tilelang_copy.py`, `sampling/copy_drafts.py`, `scheduler/draft_depth.py` and `spec_decode/adaptive_verification.py`:

- The longest match of 16 tokens or more is copied: 8 drafts first, twice as many after each full acceptance, up to 30 on `tp4-ring`, 23 on `tp2-direct` and 15 on `tp1`.
- A step verifies at most the rows laid out for it one step earlier.
- The copy is used only when it is expected to bring at least as many tokens as DSpark's block.
- A match of 8 to 15 tokens goes into DSpark's block where DSpark is unsure.
- DSpark drafts five tokens, and seven after two steps in a row that accepted at least five.
- The cutoff drops drafts that are not worth their row.

The learner (`learner.py`) works on bytes and reads only the request itself. It learns four kinds of change: a word replaced by another, a number that moves by the same amount, a piece put in or left out, and a value that follows the next record of a table. A rule that foretold wrongly loses its say.

The arms:

| Arm | Rule |
| --- | --- |
| Finds its place | The cursor finds the source again after a change; nothing is learned |
| All edits | It also applies the four kinds of change |
| Guarded | The learner drafts only within eight steps of a match of 16 tokens or more |
| Resumes at 8 tokens | No learner: for eight steps after a full copy, a match of 8 tokens is enough and the copy keeps its size |
| All edits, in hindsight | The learner's draft is used only where it turns out better: the upper bound of any gate |

`runs/*.txt` also has: each kind of change added in turn, a copy that keeps its size, a copy that resumes at 4 tokens, and a copy that is never refused.

## Text

| Set | Written by | Contents |
| --- | --- | --- |
| Agent transcripts, held out | Not our engine | 39 conversations, 600 replies, 577,915 tokens |
| Agent transcripts, tuning | Not our engine | 40 other conversations, 1,186 replies, 1.10 million tokens; the fit comes from these |
| Recorded | Our engine | 323 tool-use scenarios, 341 code replies (326 are small programs), 15 prose, 15 structured |
| Constructed | Nobody | 80 real commits of this repository as whole-file rewrites and as edit calls; 62 made-up edits |

The transcripts are private, so only counts are kept here. The constructed set is reported apart and enters no total.

Ten guards were compared on the tuning, recorded and constructed sets, under the first fit described below, and the one here was kept. That comparison's output was not saved. The held-out transcripts took no part in it; they were run once for each fit.

## Baseline check

DSpark's drafts are not recorded with the texts, so each token gets a chance of being drafted right, and every arm sees the same draws. The chances were fitted to recorded steps (`fit.py`, `runs/fit-search.log`), with a separate level for each kind of text.

| Tokens a step | Recorded | Replay |
| --- | ---: | ---: |
| Prose | 2.23 | 2.24 |
| Plain code, five drafts then seven | 3.87, 4.08 | 3.83, 3.87 |
| Structured text, five drafts then seven | 5.45, 6.38 | 5.34, 5.88 |
| Tool use | 3.70 | 3.71 |
| Whole-file rewrites, five drafts | 23.2 (4 files) | 21.6 (10 other files) |
| Agent steps without a match | 2.27 | 2.29 |
| Agent steps, match of 4 to 5 | 3.42 | 3.43 |
| Agent steps, match of 6 to 7 | 4.10 | 3.81 |
| Agent steps, match of 8 to 11 | 4.35 | 3.79 |
| Agent steps, match of 12 to 15 | 4.67 | 4.22 |
| Agent steps, match of 16 or more | 11.2 | 8.13 |

- Prose, code and tool use agree. The level of each class was fitted to its figure, so this shows only that the rules turn that level into the right number of steps.
- The chance of each of the five drafts, given the ones before, is within 0.02 of the recorded one.
- The gain from seven drafts is smaller here than recorded, so the baseline is slightly weak on code and structured text.
- Matches in these transcripts are worse than in the recorded agent hour: the first copied token is right 91% of the time after 16 tokens, against 95%. Most of the lower figures for matches come from the text. A baseline that is too weak there would flatter the learner.

The recorded figures are in [Copy drafter reach](../2026-11-17-copy-drafter-reach/README.md), [Draft calibration](../2026-11-17-draft-calibration-sizing/README.md), [Draft depth](../2026-12-25-draft-depth/README.md) and [Copy resume after an edit](../2026-12-22-copy-resume-after-edit/README.md).

**The first fit was wrong, and its results are superseded.** It made DSpark almost always right on repeated text. The baseline then refused copies and managed only 16.3 tokens a step on whole files. The guarded learner seemed to save 16% of the steps there; after the correction it saves 0.4%. Those runs are kept in `runs/first-fit/`.

## Step time

One stream on `tp4-ring`, from the 1221 reference: 20.0 ms, plus 1.82 ms for each of the first 8 rows, 1.4 ms for each of the next 9 and 1.0 ms for each one after that. A row that is laid out and not verified costs 0.18 ms.

| Drafts verified | 2.4 | 5 | 7 | 8 | 16 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step, ms | 26.2 | 30.9 | 34.6 | 36.0 | 47.2 | 61.2 |

Recorded: 25.2 ms at 2.4 drafts, 31.1 ms at 4.6, 62.7 ms on whole-file copies. `tp1` takes 62.9 ms plus 25.9 ms a row. The learner's own work is counted as free, which favours it.

## Steps and time saved

Each cell is steps saved / time saved, in percent. A negative number is a loss. Three draws of DSpark a reply.

### Agent transcripts, held out

| Text | Replies | Steps today | Finds its place, guarded | All edits | All edits, guarded | Resumes at 8 tokens | All edits, in hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code edits: edit calls | 35 | 2,864 | +1.63 / +0.61 | +2.21 / +0.46 | +2.22 / +0.96 | +1.44 / +0.54 | +8.78 / +7.59 |
| File writes | 57 | 39,282 | +1.15 / +0.59 | +1.30 / +0.39 | +1.41 / +0.82 | +0.69 / +0.30 | +4.10 / +3.56 |
| Commands | 333 | 26,625 | +0.91 / +0.37 | +1.68 / +0.74 | +1.06 / +0.48 | +1.62 / +0.79 | +6.00 / +5.32 |
| Other tool calls | 161 | 4,672 | +6.77 / +4.36 | +5.57 / +3.60 | +5.57 / +3.60 | +8.08 / +4.81 | +13.79 / +11.19 |
| Answers | 600 | 14,015 | -0.09 / -0.69 | -0.06 / -1.00 | -0.14 / -0.71 | +0.37 / +0.11 | +2.10 / +1.59 |
| Thinking | 591 | 119,683 | 0.00 / -0.01 | -0.28 / -0.46 | 0.00 / -0.01 | 0.00 / -0.01 | +0.43 / +0.45 |
| **All agent replies** | 600 | 207,141 | +0.50 / +0.24 | +0.45 / -0.04 | +0.55 / +0.28 | +0.56 / +0.31 | +2.37 / +2.19 |

### Replies our engine wrote

| Text | Replies | Steps today | Finds its place, guarded | All edits | All edits, guarded | Resumes at 8 tokens | All edits, in hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tool use | 1,276 | 58,533 | -0.01 / -0.04 | -0.35 / -0.52 | -0.03 / -0.07 | +0.03 / -0.01 | +1.06 / +1.02 |
| Plain code | 341 | 20,834 | +0.03 / -0.04 | -0.27 / -0.43 | +0.01 / -0.04 | +0.12 / -0.02 | +1.09 / +1.05 |
| Structured text | 15 | 1,191 | 0.00 / 0.00 | +0.50 / +0.56 | 0.00 / 0.00 | 0.00 / 0.00 | +3.72 / +3.56 |
| Prose | 15 | 5,306 | 0.00 / 0.00 | -0.30 / -0.41 | 0.00 / 0.00 | 0.00 / 0.00 | +0.08 / +0.08 |

### Constructed edits

| Text | Replies | Steps today | Finds its place, guarded | All edits | All edits, guarded | Resumes at 8 tokens | All edits, in hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Edit calls, real commits | 80 | 4,314 | +2.10 / +1.06 | +5.27 / +3.31 | +2.15 / +1.07 | +5.48 / +3.20 | +11.29 / +8.61 |
| Whole file, real commits | 80 | 6,057 | +1.17 / +0.53 | +1.90 / +0.54 | +0.36 / -0.17 | +1.65 / +0.68 | +5.94 / +3.29 |
| Rename, made up | 14 | 2,375 | +7.65 / +3.71 | +44.10 / +27.66 | +43.88 / +27.60 | +8.10 / +3.44 | +45.30 / +28.58 |
| One field in every record, made up | 12 | 1,382 | -3.88 / -4.25 | +30.11 / +22.97 | +28.88 / +21.88 | +17.20 / +9.56 | +37.83 / +30.03 |
| Numbered list, made up | 12 | 1,145 | 0.00 / 0.00 | +61.12 / +44.75 | 0.00 / 0.00 | 0.00 / 0.00 | +65.75 / +52.26 |
| Table to JSON, made up | 12 | 1,703 | 0.00 / -0.01 | +0.45 / -0.05 | +0.18 / +0.05 | -0.33 / -0.27 | +3.39 / +3.16 |
| JSON to table, made up | 12 | 819 | 0.00 / 0.00 | 0.00 / -0.01 | 0.00 / 0.00 | 0.00 / 0.00 | +0.45 / +0.62 |

### Spread, all edits, guarded

In brackets: 95% interval over conversations. A reply counts as faster or slower from 1% of its time.

| Text | Conversations | Steps saved, % | Time saved, % | Reply time saved, 5th / 50th / 95th | Worst reply | Replies 1% faster | Replies 1% slower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code edits: edit calls | 8 | +2.22 [+0.49, +3.88] | +0.96 [-0.26, +2.03] | -4.44 / +0.05 / +3.89 | -4.73 | 13 | 8 |
| File writes | 11 | +1.41 [+0.70, +2.07] | +0.82 [+0.24, +1.44] | -0.69 / +0.22 / +11.43 | -1.10 | 13 | 1 |
| Commands | 24 | +1.06 [+0.66, +1.39] | +0.48 [+0.10, +0.75] | -2.59 / 0.00 / +5.31 | -14.71 | 75 | 55 |
| Other tool calls | 23 | +5.57 [+4.06, +6.87] | +3.60 [+2.42, +4.86] | -4.85 / +1.01 / +11.88 | -25.32 | 82 | 25 |
| Answers | 39 | -0.14 [-0.30, +0.03] | -0.71 [-1.00, -0.45] | -24.73 / 0.00 / +5.59 | -99.28 | 56 | 188 |
| Thinking | 39 | 0.00 [-0.01, 0.00] | -0.01 [-0.02, 0.00] | -0.02 / 0.00 / 0.00 | -2.04 | 0 | 4 |
| **All agent replies** | 39 | +0.55 [+0.35, +0.74] | +0.28 [+0.15, +0.47] | -1.45 / 0.00 / +3.71 | -7.49 | 107 | 52 |
| Tool use | 323 | -0.03 [-0.06, -0.01] | -0.07 [-0.10, -0.04] | -0.05 / 0.00 / 0.00 | -18.58 | 7 | 22 |
| Plain code | 341 | +0.01 [-0.02, +0.05] | -0.04 [-0.08, 0.00] | 0.00 / 0.00 / 0.00 | -1.09 | 0 | 2 |
| Structured text | 15 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 / 0.00 | 0.00 | 0 | 0 |
| Prose | 15 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 / 0.00 / 0.00 | 0.00 | 0 | 0 |
| Edit calls, real commits | 80 | +2.15 [+1.39, +2.93] | +1.07 [+0.39, +1.75] | -2.73 / +1.51 / +5.52 | -3.88 | 47 | 12 |
| Whole file, real commits | 80 | +0.36 [-0.52, +1.23] | -0.17 [-0.90, +0.42] | -1.15 / +0.45 / +2.66 | -8.85 | 24 | 6 |
| Rename, made up | 14 | +43.88 [+39.28, +48.81] | +27.60 [+24.04, +31.37] | +19.45 / +25.08 / +41.00 | +19.45 | 14 | 0 |
| One field in every record, made up | 12 | +28.88 [+27.04, +30.78] | +21.88 [+20.02, +23.93] | +17.05 / +21.06 / +29.25 | +17.05 | 12 | 0 |

## Who loses

- **Without the guard, ordinary text loses.** The cursor follows chance repeats, and its draft replaces a DSpark draft that would have been accepted: 128 of 600 agent replies, 321 of 1,276 tool-use replies and 62 of 341 code replies are at least 1% slower. They need more steps, not only dearer ones.
- **The guard removes most of that.** 52 agent replies, 22 tool-use replies and 2 code replies stay slower. The agent losers have a median of 241 tokens; together they lose 2.7 s over 4,197 steps.
- **Short answers still lose** 0.71% of their time under the guard. The worst agent reply takes 7.5% longer.
- **The guard also removes some gains.** Edit calls fall from 3.3% to 1.1% of the time and numbered lists from 45% to nothing, because those edits come without a 16-token match just before them.
- **Whole files can lose from the learning itself.** The worst, -8.8%, is a manifest full of checksums, where the word rule applies old replacements in the wrong places. Without the word rule the same file gains 1.1%.

## If the assumptions are wrong

Time saved, percent. One draw each, except the first two rows.

| Assumption | Agent replies: all edits, guarded | Agent replies: resumes at 8 | Agent replies: in hindsight | Edit calls: all edits, guarded | Whole file: all edits, guarded |
| --- | ---: | ---: | ---: | ---: | ---: |
| As fitted | +0.28 | +0.31 | +2.19 | +1.07 | -0.17 |
| Step time from the engine's own row price | +0.39 | +0.43 | +2.33 | +1.51 | 0.00 |
| DSpark better everywhere | +0.21 | +0.23 | +2.10 | +0.96 | -0.17 |
| DSpark worse everywhere | +0.37 | +0.27 | +2.27 | +0.72 | -0.30 |
| DSpark lost at an edit | +0.33 | +0.32 | +2.28 | +0.82 | -0.16 |
| DSpark foresees the edit | +0.18 | +0.01 | +2.00 | +0.96 | -0.19 |
| DSpark worse at repeated text | +0.30 | +0.52 | +2.57 | +1.71 | -1.68 |
| DSpark better at repeated text | +0.30 | +0.12 | +2.02 | +3.58 | +1.34 |
| One Spark (`tp1`), 15 copied drafts at most | -0.01 | +0.04 | +1.67 | +0.27 | -0.04 |

No assumption lifts the guarded learner above 0.4% of the time on agent replies.

## Limits

- **DSpark is simulated.** Its real drafts right after an edit decide the result, and they were not recorded with these texts. The earlier idea was replayed the same way, promised up to 1.9% fewer steps, and then saved 0 of 276 and 1 of 610 on GB10. Its record gives the reason: the real DSpark is already confident right after an edit. These figures probably lean in the learner's favour too.
- **We have no recorded file edits by our engine.** Its tool calls have a median of 23 tokens. The 35 edit calls among the agent transcripts come from 8 conversations; that is too few to judge code edits alone.
- **The transcripts are another model's text.** Ours may repeat more or less.
- **Structured text and prose have 15 replies each, from one prompt each.** They cannot stand for tables or records in general.
- One stream only. With more streams a longer draft costs the others more.

A replay on recorded DSpark drafts would settle the first point. The 445 agent turns recorded for [Copy drafter reach](../2026-11-17-copy-drafter-reach/README.md) have them; they are on a node that was in use.

## Commands

Inputs, built where the Git history is (`recorded.jsonl` sha256 `93f24f738e6d4afb…`, `edits.jsonl` `42dc2e12a6766dcc…`):

```sh
python3 sets.py recorded <repository> <SparkModelBench checkout>/leaderboard/runs recorded.jsonl
python3 sets.py edits <repository> 01a738b523c edits.jsonl
```

Everything else, CPU only on one Spark, in the image `spark-ds41f:1214` without network:

```sh
VAL=<held-out token file> TRAIN=<tuning token file> ./run.sh <folder with the two inputs> <transcripts folder> <output folder>
```

The fit: `python3 fit.py <tokenizer.json> <tuning ids> search`. No run failed. No engine was started, so there are no memory, quality or first-token figures. No pass mark was set beforehand.
