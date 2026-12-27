# Two decode steps a pause while few requests write

Base commit: `408d19a2` (candidate-90). Measured on 2026-12-27 on eight DGX Sparks behind one switch, driver 620.73.04, kernel 7.0.0-1028. **Result: while a 130k document is read, 4 streams write 81% faster and 8 streams 57% faster. The document takes 17% and 24% longer. The answers are the same.**

**We measured an earlier form of this change,** see "What ran". The comparison is on top of the even expert split (#1519), not on plain candidate-90.

## Hypothesis

A 32k chunk pauses seven times and gives the streams one step each time. Beside a 130k prompt four streams fall from about 275 to 33 tok/s together. A step of four streams takes 30 to 40 ms, so a second step a pause should nearly double their rate and cost the prompt about 1 s.

With many writers the trade turns: a step of 32 takes about 85 ms, and a second one would add 0.6 s to a chunk that computes in 1.6 s. So the second step stops above eight writers. We only know these step times on eight nodes, so every other node count keeps one step.

## Change

`_spark_interleave_steps` replaces the constant in the three places that read it. It returns, in this order:

1. the profile's `max_interleave_steps`, if it sets one (only `1` is accepted, as before);
2. one, unless the engine runs on eight nodes;
3. two while at most eight requests write, else one.

**The profile's number now reaches the scheduler.** `get_prefill_layer_segments_config` accepted `max_interleave_steps` and dropped it. The released `tp8-switched` inherits `1` from `tp4-ring`, so with that recipe nothing changes. A profile that wants the rule has to drop the setting:

```json
"unset": ["scheduler.prefill_layer_segments.max_interleave_steps"]
```

`config/cluster.json` stays as it is, because it must match the newest release.

## What ran

B is what we serve: candidate-90 with the even expert split and this rule. A is the same without the rule, so the arms differ only in `scheduler/mixin.py`. `base.json` lists our site's settings.

The measured file had the third rule above and not the first two. It ignored the `1` in the profile, as the released code does, and it did not check for eight nodes. On eight nodes with no number in the profile, it and this change give the same steps: `count_steps.py` counts them in the step loop of your `tests/test_deep_prompt_pacing.py`. While a 130k document is read, 4 and 8 streams get 64 steps and 9 and 16 streams get 32. The released code gives 32 to all of them. So with this change the profile has to drop `max_interleave_steps` to get the results below. The two conditions themselves are only covered by the tests.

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

**Sixteen streams write 2.5% faster, and we see no cause in the code.** In your step loop both versions run 32 steps beside 16 streams. The difference is about 25 tokens a document, less than one step. It may be chance: with two boots an arm, both B boots land above both A boots one time in six. We did not record the steps of the engine.

Two boots had a few small requests of another GPU job (B1 five, A2 one). `runs/trial.json` lists them.

## Not measured

- The first token of a short request that arrives while the document is read. You report it in `2026-12-15-layer-preemption`; we have no number for it.
- More than one document at a time, any node count other than eight, Sonar.
- This change exactly as it stands, on the nodes.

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

`test_prefill_interleave_steps.py` has 28 cases on the pause functions: the number of writers, the node count and the profile's number. `test_cluster_features.py` checks that the number reaches the scheduler. In the candidate-90 image without a GPU, `tests/v1/core` and `tests/test_cluster_features.py` give 2,099 passed and 3 failed; the released code gives 2,070 passed and the same 3 failed. Those three need a GPU. On a machine without a GPU vLLM names no device type, so a small plugin set it to `cpu`.

## What you have already measured

`experiments/2026-12-15-layer-preemption` tried two steps with five longer pieces a chunk and settled on one step with eight shorter ones. We found no run there with two steps and the eight short pieces.
