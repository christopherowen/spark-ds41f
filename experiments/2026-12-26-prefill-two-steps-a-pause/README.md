# Two decode steps a pause while few requests write

Base commit: `408d19a2` (candidate-90). Measured on 2026-12-27 on eight DGX Sparks behind one switch, driver 620.73.04, kernel 7.0.0-1028. **Result: while a 130k document is read, 4 streams write 81% faster and 8 streams 57% faster. The document takes 17% and 24% longer, and by the time it is read the streams have lost 3 to 6% and 7 to 10% more tokens in total. The answers are the same.**

**The rule was too wide, and we narrowed it on 2026-12-27.** It also gave two steps to short new parts of a long conversation. There the second step delays the first token by 36 to 75%, see "New parts of a conversation". Now only a prompt with more than 32,768 new tokens gets two steps. On the nodes the new parts that pause take as long as with one step again, and the 130k document keeps the numbers of the trial, see "The narrowed rule on the nodes".

**The trial measured an earlier form of this change,** see "What ran". The comparison is on top of the even expert split (#1519), not on plain candidate-90.

## Hypothesis

A 32k chunk pauses seven times and gives the streams one step each time. Beside a 130k prompt four streams fall from about 275 to 33 tok/s together. A step of four streams takes 30 to 40 ms, so a second step a pause should nearly double their rate and cost the prompt about 1 s.

With many writers the trade turns: a step of 32 takes about 85 ms, and a second one would add 0.6 s to a chunk that computes in 1.6 s. So the second step stops above eight writers. We only know these step times on eight nodes, so every other node count keeps one step.

## Change

`_spark_interleave_steps` replaces the constant in the three places that read it. It returns, in this order:

1. the profile's `max_interleave_steps`, if it sets one (only `1` is accepted, as before);
2. one, unless the engine runs on eight nodes;
3. one, if the prompt has 32,768 new tokens or fewer. New tokens are those not found in the prefix cache, and the whole prompt counts, not what is left of it: the last chunk of a 130k document still gets two steps;
4. two while at most eight requests write, else one.

**The profile's number now reaches the scheduler.** `get_prefill_layer_segments_config` accepted `max_interleave_steps` and dropped it. The released `tp8-switched` inherits `1` from `tp4-ring`, so with that recipe nothing changes. A profile that wants the rule has to drop the setting:

```json
"unset": ["scheduler.prefill_layer_segments.max_interleave_steps"]
```

`config/cluster.json` stays as it is, because it must match the newest release.

## What ran

B is what we served until the afternoon of 2026-12-27: candidate-90 with the even expert split and this rule. A is the same without the rule, so the arms differ only in `scheduler/mixin.py`. `base.json` lists our site's settings.

The measured file had only the fourth rule above. It ignored the `1` in the profile, as the released code does, it did not check for eight nodes, and it did not look at the length of the prompt. For a 130k document on eight nodes, with no number in the profile, it and this change give the same steps: `count_steps.py` counts them in the step loop of your `tests/test_deep_prompt_pacing.py`. 4 and 8 streams get 64 steps while the document is read, 9 and 16 streams get 32. The released code gives 32 to all of them. So with this change the profile has to drop `max_interleave_steps` to get the results below. The length of the prompt has run on the nodes since. The check for eight nodes and the profile's number are covered only by the tests and by `count_steps.py`.

## Trial

Four boots, A1 B1 B2 A2. In each boot one 130k document alone, then beside 4 streams three times, 8 streams three times and 16 streams twice, at `T=0` with the same texts. Once per boot, on the first node, after four fixed questions, with nothing else on the server:

```
python3 client.py --url http://127.0.0.1:PORT --model SERVED_NAME --out A1.json
```

`client.py` is an English copy of the script we ran: against a stand-in server both send the model the same 78 requests and get the same answer hashes. It differs from that script in three ways:

- It counts tokens with thinking off, as the requests are sent. The script we ran did not send that setting to `/tokenize`. Our server has thinking off by default, so the documents are the same. On a server without that default the old count is 26 tokens too high, and all three documents come out different.
- `--out` must name a new file. The script we ran replaced an old one.
- The file is saved as the run goes on. `complete` in it is false until every check has passed, and what stops a run is kept as `error`.

Marks, set before the trial. A boot counts as the median of its repeats:

| Mark | Limit | 4 streams | 8 streams | 16 streams |
|---|---|---:|---:|---:|
| Streams write faster while the document is read | at least 40% at 4 and 8, every B boot above every A boot; within 5% at 16 | +81.4% | +57.3% | +2.5% |
| Document takes longer | at most 25% at 4 and 8; within 5% at 16 | +16.5% | **+24.1%** | +0.2% |
| Longest gap in a stream grows | at most 0.2 s at 4 and 8 | +0.03 s | -0.10 s | -0.01 s |
| Two boots of one arm, streams | within 10% at 4 and 8, 5% at 16 | 0.8%, 2.0% | 1.8%, 1.0% | 0.4%, 0.2% |
| Two boots of one arm, document | within 5% | 0.9%, 1.3% | 0.4%, 1.1% | 0.2%, 0.8% |
| Answers | the same in all boots | yes | yes | yes |

The 5% for the document was 3% at first. We raised it before the trial, because boots of one version had differed by up to 2.5% the night before (`runs/document-beside-streams.json`, the mean of each pair), close to that limit. This trial would have passed at 3% too.

The boots, median of the repeats:

| Streams | | A1 / A2 | B1 / B2 |
|---:|---|---:|---:|
| 4 | streams while reading, tok/s together | 32.8 / 33.0 | 59.1 / 60.3 |
| 4 | document, s | 7.50 / 7.43 | 8.76 / 8.65 |
| 8 | streams while reading | 63.5 / 62.4 | 98.6 / 99.6 |
| 8 | document | 8.04 / 8.01 | 10.02 / 9.90 |
| 16 | streams while reading | 110.6 / 111.1 | 113.5 / 113.7 |
| 16 | document | 8.51 / 8.53 | 8.57 / 8.50 |

Alone, the document takes about 6.0 s in every boot. `runs/trial.json` has every repeat.

**Eight streams only just pass.** 24.1% is close to our limit of 25%, and B1 against A2 alone gives 25.0%. The document takes about 1.9 s longer beside eight streams and 1.2 s beside four, so each of its 32 extra steps costs about 60 and 39 ms. A lower limit than eight writers would trade less; we have not measured one.

**The second step does not give the streams more text in total.** They write faster while the document is read, but it is read for longer. We counted this after the trial and had set no mark for it: the tokens the streams did not write until the document was read, against their rate just before it (289, 379 and 511 tokens/s together, the mean of all runs).

| Streams | Tokens the streams lose, one step | Two steps | |
|---:|---:|---:|---:|
| 4 | 1,909 | 1,998 | +5% |
| 8 | 2,531 | 2,790 | +10% |
| 16 (one step in both) | 3,408 | 3,390 | -1% |

These are medians of the repeats, the mean of two boots. The percentage depends on the count: with means instead of medians, or with the rate before each single run, it is 3 to 6% beside 4 streams and 7 to 10% beside 8. Mostly the first repeat of a boot moves it. The tokens written during the document are counted directly: beside eight streams they write 500 tokens in 8.03 s with one step and 986 in 9.96 s with two. The extra 1.93 s bring 486 tokens, and with no document the streams write about 730 in that time.

What the streams get is a steadier flow: beside eight streams each one writes 12 tokens/s during the document instead of 8.

**Sixteen streams write 2.5% faster, and we see no cause in the code.** In your step loop both versions run 32 steps beside 16 streams. The difference is about 25 tokens a document, less than one step. It may be chance: with two boots an arm, both B boots land above both A boots one time in six. We did not record the steps of the engine.

Two boots had a few small requests of another GPU job (B1 five, A2 one). `runs/trial.json` lists them.

## New parts of a conversation

An agent sends its history again with a new part. Only the new part is read, but from 4,096 tokens on it pauses seven times a chunk like a document. We measured this only after the trial. One boot with one step (your scheduler) and our running engine with the rule of the trial, both with `min_tokens` 4,096, eight streams writing, medians of eight repeats.

**History 40k**

| New tokens | First token, one step | Two steps | | Streams while reading, tok/s, one step | Two steps | Tokens the streams lose, one step | Two steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 0.43 s | 0.46 s | +6% | 134 | 120 | 104 | 111 |
| 3,900 | 0.52 s | 0.54 s | +5% | 95 | 100 | 139 | 142 |
| 4,300 | 0.82 s | 1.35 s | **+65%** | 190 | 235 | 144 | 174 |
| 6,000 | 0.88 s | 1.44 s | **+63%** | 191 | 210 | 158 | 219 |
| 8,000 | 0.98 s | 1.51 s | **+55%** | 157 | 202 | 200 | 247 |
| 12,000 | 1.14 s | 1.70 s | **+49%** | 143 | 180 | 253 | 315 |
| 24,000 | 1.69 s | 2.30 s | **+36%** | 92 | 135 | 455 | 521 |

**History 60k,** where a multiple of 32,768 tokens falls 6,144 tokens into the new part and cuts it there

| New tokens | First token, one step | Two steps | | Streams while reading, tok/s, one step | Two steps | Tokens the streams lose, one step | Two steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 0.45 s | 0.46 s | +4% | 116 | 122 | 118 | 119 |
| 3,900 | 0.52 s | 0.55 s | +5% | 107 | 95 | 142 | 157 |
| 4,300 | 0.81 s | 1.41 s | **+75%** | 223 | 217 | 126 | 223 |
| 6,000 | 0.95 s | 1.48 s | **+55%** | 203 | 219 | 169 | 244 |
| 8,000 | 1.02 s | 1.49 s | **+46%** | 152 | 196 | 232 | 260 |
| 12,000 | 1.53 s | 2.59 s | **+69%** | 184 | 212 | 296 | 438 |
| 24,000 | 2.10 s | 3.17 s | **+51%** | 130 | 175 | 519 | 642 |

"Tokens the streams lose" is what the eight streams did not write until the first token came, against 377 and 365 tokens/s with nothing beside them, measured in the boot with one step.

**From 4,300 to 24,000 new tokens the second step costs everyone.** The first token comes 36 to 75% later, over the 25% we had set as our limit for the document. The streams mostly write faster meanwhile, but the wait is longer, and they lose more tokens in total at every size. The answers are the same in all 112 pairs. The two sizes below the threshold, which the change does not touch, differ by 4 to 6%.

The limit of 32,768 was set before this measurement as "more than one chunk". Nothing between 24,000 and 130,000 new tokens is measured. `runs/new-parts.json` has every reading.

## The narrowed rule on the nodes

One boot on 2026-12-27, with the client, the texts and the settings of the runs above. It ran `scheduler/mixin.py` of this pull request, byte for byte, with the released config parser. That parser drops the profile's number, so nothing had to be unset.

**This engine has `min_tokens` 8,192,** which is a separate change. A chunk under 8,192 tokens is read in one piece there, so only new parts with a longer chunk say something about this rule. First token beside eight streams, medians of eight:

| History | New tokens | One step, `min_tokens` 4,096 | Wide rule, 8,192 | Narrowed rule, 8,192 | Narrowed against wide |
|---|---:|---:|---:|---:|---:|
| 40k | 12,000 | 1.14 s | 1.66 s | 1.16 s | -30% |
| 40k | 24,000 | 1.69 s | 2.18 s | 1.69 s | -22% |
| 60k | 24,000 | 2.10 s | 2.43 s | 1.99 s | -18% |

At 60k the first 6,144 tokens are a chunk of their own and do not pause, so that row is not a clean comparison with one step. The sizes with no chunk of 8,192 tokens or more get no pauses under either rule and differ by at most 3.5%.

The 130k document, median of the repeats:

| Streams | | B1 / B2 of the trial | Narrowed rule |
|---:|---|---:|---:|
| 4 | streams while reading, tok/s together | 59.1 / 60.3 | 57.3 |
| 4 | document, s | 8.76 / 8.65 | 8.71 |
| 8 | streams while reading | 98.6 / 99.6 | 99.4 |
| 8 | document | 10.02 / 9.90 | 9.87 |
| 16 | streams while reading | 113.5 / 113.7 | 112.3 |
| 16 | document | 8.57 / 8.50 | 8.52 |

Before this run we had set these limits: the three new parts at least 10% earlier than with the wide rule and at most 10% later than with one step, the sizes read in one piece within 10% of before, the document and the streams within 10% of B1 and B2, a median longest gap of at most 0.85 s, the same answers. All are met. `runs/narrowed-rule.json` has every reading.

## Not measured

- The first token of a short request that arrives while the document is read. You report it in `2026-12-15-layer-preemption`; we have no number for it.
- More than one document at a time, any node count other than eight, Sonar.
- The profile's number on the nodes. Our engine has the released config parser, which drops it.
- The narrowed rule with `min_tokens` 4,096, as released.
- New parts between 24,000 and 130,000 tokens.
- A new part that arrives while a document is read. It still waits through the document's two steps a pause. Only the start of the next chunk takes one step when a shorter part waits too.

## Earlier runs

None of these isolates the change. One 130k document beside streams that write a long story, driver 580.196.07, kernel 7.0.0-1027, temperature 0.7, one line a repeat:

| Steps a pause | Boot | Streams | Document | Streams before | Streams while reading | Longest gap |
|---|---|---:|---:|---:|---:|---:|
| 1 | Dec 25, 22:36 | 4 | 7.7 s | 274 tok/s | 33 tok/s | 0.4 s |
| 1 | | 4 | 7.7 s | 269 | 34 | 0.4 s |
| 1 | | 4 | 8.1 s | 279 | 33 | 0.5 s |
| 1 | | 4 | 7.7 s | 283 | 35 | 0.5 s |
| 1 | Dec 26, 12:02 | 4 | 7.8 s | 288 | 35 | 0.4 s |
| 1 | | 4 | 7.8 s | 282 | 32 | 0.5 s |
| 2, always | Dec 26, 12:09 | 4 | 9.0 s | 275 | 59 | 0.6 s |
| 2, always | | 4 | 9.1 s | 281 | 54 | 0.3 s |
| 2, up to eight writers | Dec 26, 12:47 | 4 | 9.1 s | 275 | 61 | 0.5 s |
| 2, up to eight writers (one step here) | | 16 | 8.5 s | 557 | 112 | 0.5 s |

Every boot differs from the others in something else: the seats, the KV size, the profiler, the L2 prefetch limit or the split of the experts. `runs/document-beside-streams.json` lists it, with twelve more readings beside eight streams (six boots with the rule on, the versions of the trial): the document took 9.7 to 10.3 s.

## Tests

`test_prefill_interleave_steps.py` has 37 cases on the pause functions: the number of writers, the length of the new part, the node count and the profile's number. `test_cluster_features.py` checks that the number reaches the scheduler. In the candidate-90 image without a GPU, `tests/v1/core` and `tests/test_cluster_features.py` give 2,108 passed and 3 failed; the released code gives 2,070 passed and the same 3 failed. Those three need a GPU. On a machine without a GPU vLLM names no device type, so a small plugin set it to `cpu`.

## What you have already measured

`experiments/2026-12-15-layer-preemption` tried two steps with five longer pieces a chunk and settled on one step with eight shorter ones. We found no run there with two steps and the eight short pieces.
