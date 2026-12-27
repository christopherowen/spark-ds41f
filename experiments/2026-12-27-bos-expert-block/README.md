# Do a collapsed row again off the BOS experts, and send every token when it is sampled

**Question (owner, 2026-12-27):** today every sampled token is held one step, checked, and swapped for its runner-up if
its row collapsed onto the BOS. Can blocking the experts behind the collapse replace that, and save the held step?

**Rule (owner, 2026-12-27):** the output may change where DeepSeek's own arithmetic would have failed. It may not change
where it would not have. That rules out blocking the experts for every row, which was built and measured first.

**What the branch does.** Every row runs DeepSeek's arithmetic. When the detector flags a row, the token stays, and the
next step computes that one row again with 16 of the 15,360 experts out of its reach. The token itself is never at fault
(what its row predicts next is), so nothing has to be held: each token goes to the client in the step that samples it.

Measured on base commit dc3f0229c6f (candidate-91 r1), image `spark-ds41f:exp-candidate-91-r1`, one Spark (sp5). The changed
files are mounted over the image's: [redo.json](redo.json), with [redo/vllm.patch](redo/vllm.patch) for vLLM's three.
Candidate-91 r2 is merged since. It changes one engine file, `runner/mixin.py` (grammars mask the vocabulary shard), and
only for two Sparks or more.

## Which experts

1. [screen.py](screen.py) `find` records the six experts of every row in every layer, for the BOS, for collapsed rows
   and for ordinary text. A BOS always takes the same 240, because it sees only itself.
2. [column.py](column.py) reads from the checkpoint how strongly each expert writes the BOS's runaway residual column, 2455.
3. The rule: experts the BOS uses in layers 15 to 31 that write the column at least twice as strongly as the layer's
   median expert. That gives 15 (`writers` in [lists.json](lists.json)).
4. One more, 18:147, found by testing: with the 15 alone, 4 of 36 greetings and 3 of 48 copies still broke
   (`trace.jsonl`, `speed.jsonl`).

| Layer | 15 | 16 | 18 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Experts | 70, 355 | 3 | 147 | 180 | 320 | 121 | 268 | 339 | 244 | 170 | 223 | 7 | 18, 243 | 370 |

The numbers belong to the 1214 checkpoint, so the engine uses them only for it (`sink_experts` in `sampling/sink.py`).

Prompts that collapse, by block list (the row's next-token distribution is the BOS's own):

| Prompts | Nothing blocked | The 15 | The 16 |
|---|---:|---:|---:|
| The 145 failing points of the distance record (branch `exp/2026-12-27-bos-distance`) | 129 | 0 | 0 |
| 288 prompts the list was not chosen on | 31 | 0 | 0 |
| 96 short chats under 12 system prompts | 90 | 0, but 27 weak | 0 |

Taking one expert out of the 15 (49 failing prompts, `loo.jsonl`): without 22:121, 18 collapse again; 21:320, 8;
23:268, 4; 25:244 and 26:170, 1 each; the others 0.

## Ruled out: blocking the experts for every row

It stops every collapse in the table above and needs no detector. It also changes ordinary text. Over 27,218 tokens the
mean log-probability moves by +0.0006 ± 0.0007, so quality is level, but the 16 serve 0.38 of a text row's 240 slots, and
103 of 104 sampled points keep their top token with a median divergence of 0.0012. Under the owner's rule that is enough
to drop it.

## How the redo works

- **Router** (`tilelang/router.py`): a row whose id is `REDO_ROW_ID` routes with the checkpoint's bias and minus infinity
  at its layer's sink experts. Every other row, BOS and image rows included, routes as before, bit for bit.
- **Decision step** (`sampling/tilelang_sampling.py`): a sunk draft zero is kept and marked (`tries`). A sunk row of an
  accepted drafter token ends the step at that token, which becomes the next draft zero, marked. A row that is still sunk
  when it is done again stands, as DeepSeek computed it.
- **Scheduler** (`scheduler/mixin.py`, vLLM's `scheduler.py`): a token goes to the client in the step that samples it and is
  not sent again when it is committed. A preempted request commits the token its client already has.

Before building it, the redo was tried by hand on one row at a time (`redo.py`, `redo.jsonl`):

| Rows | Flagged | Right after one redo |
|---|---:|---:|
| 28 greedy replies, 12 with nothing flagged | 16 | 16, all at 98.7% or more |
| 241 prompts that end where the collapse strikes | 218 | 217 |

Every flagged row was a real failure: DeepSeek's best guess was under 10% in the replies and at most 20% in the prompts. The
detector missed one collapse, which led to the next section.

## The detector missed weak collapses

A plain "hey" with thinking off gave "How can\n can I help you today?" with nothing flagged, on this branch's first build and on
candidate-91 alike. The old rule flagged a row above 70,000 in column 2455, or above 40,000 if its hidden state was also like the
BOS's (cosine 0.7 or more). [redo-probe.json](redo-probe.json) and [readings.py](readings.py) recorded both readings:

| Rows | Collapsed | Old rule flags | Likeness to the BOS alone flags |
|---|---:|---:|---:|
| 404 prompts: the failing points, the short chats, 192 close variants | 291 | 284 | 291 |
| 9,241 words of ordinary and number-heavy replies | 1 | 0 | 1 |

| | Column 2455 | Likeness to the BOS |
|---|---:|---:|
| Collapsed rows | 17,920 to 98,816 | 0.87 to 0.99 |
| All other rows | up to 51,712 here, 64,256 in the December survey | up to 0.17 |

The column cannot separate the two, and the likeness does so with nothing in between. So the likeness now decides, and the
column (above 5,000) only picks the rows worth comparing. This also ends the case where a large column value alone changed a
token. The one collapse in ordinary text is real: a Chinese table came out as `| 城市 |  \x08人口`, best guess 3.6%.

## Results on one Spark

`plain` is candidate-91 as it is ([plain.json](plain.json)): it holds every token a step and swaps a collapsed row's for its
runner-up. `redo` is this branch at 967db350594 ([redo.json](redo.json)). Each boot was fresh and ran `speed.py`, then
`replies.py`.

**Replies.** [replies.py](replies.py) asks every question behind the failing points (out to 3,154 tokens), and the short chats
under each system prompt with thinking off and on, all greedy and at temperature 1: 680 replies a boot. These prompts were
chosen because they collapse, so the counts are not a rate for ordinary use. [right.py](right.py) scores them.

| | redo, boot 2 | redo, boot 3 | plain, boot 1 |
|---|---:|---:|---:|
| Exact JSON after a long prompt, right | 176 of 178 | 176 of 178 | 1 of 178 |
| Exact JSON in a short chat, right | 92 of 96 | 92 of 96 | 26 of 96 |
| `speed.py`'s exact copies, right | 47 of 48 | 47 of 48 | 30 of 48 (both boots) |
| The same with thinking on | 48 of 48 | 48 of 48 | not run |
| Words drawn from a collapsed row | 0 of 13,158 | 0 of 13,158 | 3 of 13,489 |
| Rows done again (`plain`: tokens swapped) | 473 | 473 | 760 |
| Still sunk the second time | 0 | 0 | |

- The swap is what breaks `plain`'s JSON: the runner-up of a right token is a wrong one, as in `{"ok":[true]}`.
- A word counts as collapsed if its row's distribution was the BOS's own, read from the logprobs, not from the detector.
- `redo`'s misses are all at temperature 1 and coherent: the model talks about the JSON instead of repeating it.
- **Where DeepSeek does not fail, nothing changes.** Of the greedy replies, 101 had no flagged row on either engine, and all
  101 are word for word the same. So are the four 200-token replies of `speed.py`, on every boot. The always-on block
  changed all four.

**Speed**, one stream, medians:

| Boot | Repeated prompt, 60 tokens | Repeated, 930 | New, 60 | New, 930 | Eight 200-token replies, whole | Tokens/s after the first |
|---|---:|---:|---:|---:|---:|---:|
| redo-1 | 92.8 ms | 91.8 ms | 1,724 ms | 8,194 ms | | 17.41 |
| redo-2 | 96.9 ms | 80.0 ms | 1,956 ms | 7,974 ms | 96.47 s | 17.76 |
| redo-3 | 100.8 ms | 80.9 ms | 1,862 ms | 7,875 ms | 96.68 s | 17.72 |
| merged | 115.3 ms | 81.5 ms | 2,544 ms | 7,870 ms | 96.41 s | 17.83 |
| plain-1 | 195.6 ms | 163.4 ms | 2,080 ms | 8,195 ms | 96.78 s | 18.04 |
| plain-2 | 184.5 ms | 157.7 ms | 1,974 ms | 8,035 ms | 95.88 s | 18.08 |
| today-1 | 196.5 ms | 185.0 ms | 1,782 ms | 8,418 ms | | 17.82 |
| today-2 | 202.7 ms | 176.0 ms | 2,151 ms | 8,328 ms | | 18.08 |

- **The first word comes one step sooner:** about half the wait for a prompt already saved. For a new prompt the step saved
  is lost in the spread at these sizes. For the 20-token questions of the 200-token replies it is about 1.25 s, not 1.5 s.
- **Decode is level.** Whole replies average 96.58 s against 96.33 s, with 0.9 s between the two `plain` boots. The last
  column reads 2% lower only because its clock starts at the first word, which `plain` sends a step late.
- **The redo adds about 0.04 ms to a step** ([step_cost.py](step_cost.py), `runs/step-cost.txt`): 0.5 us in each of 40
  routers and 14 us once.
- merged is this branch at cf936acac61, with r2 merged, and 4 repeats instead of 12: 47 of 48 copies right.
- redo-1 ran the old detector limits, on a boot that had already served requests, and with 8 repeats instead of 12.
  today-1 and today-2 are candidate-91's rule on the screening overlay, with nothing blocked.

## Tests

On a Spark, in the candidate-91 image with this branch's files, and again after merging r2 with its grammar tests, these pass:
`tests/v1/core`, `tests/v1/engine`, `tests/v1/spec_decode`, `tests/v1/worker/gpu`, `test_gpu_tilelang_sampling`,
`test_gpu_sampler_extensions`, `test_gpu_sink`, `test_gpu_shard_grammar`, `test_deepseek_v41_tilelang_router` and `_pdl`,
`test_lite`, `test_cluster_features` and `test_prepare_kernels`. `tests/v1/core` needs
`scripts/release_tests/deepseek_models.py`, or 67 of its tests look for models the node does not have.

## Limits

- **A collapsed last prompt row is not done again**, as today: its request has no token of its own yet. It happens when a
  client sends the start of the reply itself, or the text of an earlier one.
- A row that is still sunk the second time stands (1 of 218 above).
- One Spark only. Three and four Sparks have not run this.

## To integrate

1. Merge this branch into the candidate (r2 is already merged here), and add [redo/vllm.patch](redo/vllm.patch) to the end of
   its vLLM series (`experiments/2026-12-27-candidate-91/vllm-r11/series` for candidate-91). It changes `scheduler.py`,
   `request.py` and `model_runner.py`, and applies without fuzz on that series.
2. Set `"sink": null` in every profile of the candidate, as [redo.json](redo.json) does. They inherit the 1221 release's old
   limits (70,000 and 40,000), and the engine now refuses to start with them.
3. Build, then on **three and four Sparks**, which have not run this: `speed.py` and `replies.py` on two fresh boots (0 words
   from a collapsed row, 0 replies still sunk), the usual suites, and repeated greedy prompts for identical output. The redo
   mark is worked out on each rank from its own copy of the detector's flags, so the ranks have to agree.
   The prompt files are on `exp/2026-12-27-bos-distance`, in `experiments/2026-12-27-bos-distance/runs/`. On the head node, from
   this folder:

   ```bash
   python3 speed.py OUT.jsonl --arm LABEL
   python3 replies.py REPLIES.jsonl --arm LABEL --points R/edge.jsonl R/dense-129-420-3.jsonl R/words-0.jsonl \
     R/words-data.jsonl R/words-red.jsonl R/words-the.jsonl R/far-the.jsonl
   python3 right.py REPLIES.jsonl BASELINE_LABEL
   ```

4. On promotion: drop the old keys from `config/cluster.json`, `scripts/recipe.py` (`_validate_sink`) and
   `tests/test_recipe.py`, and change what `docs/benchmarks.md` and `docs/current-state.md` say of the held token.

Separate changes, not needed for this one:

- The runner-up of every draw and the old cut (`SinkAlternates`, `sink_cut`, `cut_cols`) are still computed or declared, and
  nothing uses them now.
- Doing a collapsed last prompt row again (see Limits).
