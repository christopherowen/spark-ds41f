# Prompt attention in two halves past four ranks

Base commit: `408d19a2` (candidate-90). Measured from 2026-12-26 to 28 on eight DGX Sparks behind one switch. **Result: in three trials a 130k prompt is 2.9, 3.7 and 3.4% faster with the same answers. One check in our production between the last two showed only 0.7%, and we do not know why. Whether streams write slower with the change is open: in the third trial eight streams wrote 0.63% slower, but one boot was off, so by our own rule there is no verdict. At 29k and 32k the first two trials show a gain, and there is no verdict.**

## Hypothesis

AB_FFN hides the exchange of the expert input under work of the other half, and its split fits four ranks. On eight ranks each rank has half the work and receives 7/8 of the rows instead of 3/4, so the GPU waits.

A trace of one 29,376-token chunk on eight nodes, candidate-90 without the even split, average of the ranks: 106 ms of 1,304 ms the GPU is idle, 91 of them waiting for other nodes:

| Waiting for | ms |
|---|---:|
| expert input, Half A | 42 |
| expert input, Half B | 21 |
| expert output coming back | 20 |
| the gather before attention | 8 |

With this change a rank computes attention and WO for Half A's rows first and sends them. Attention for Half B's rows then runs while Half A's input travels. It is active past four ranks and from 2,048 local rows (16k tokens on eight ranks). Decode, mixed steps and TP1 to TP4 run as before.

## Marks

We planned two boots an arm, with two boots of one arm at most 1.0% apart. After four boots that failed at three points (1.5% at 16 streams, 1.3% at 29k and 32k), so we added one more pair. **We wrote the rule for it after seeing the first two pairs:** all six boots count, the standard deviation of one boot, pooled over both arms, may be at most 0.71% (the same limit, restated for three boots), and there is no fourth pair. The gain marks stayed.

**Pooling matters here, and we knew it when we chose it.** Taken alone, the three boots with the change deviate by 0.77% at 16 streams, 0.77% at 29k and 1.00% at 32k. A limit for each arm would fail at all three.

Gain marks: at least 1.5% at 32k and 130k with every B boot faster than every A boot, and 29k no slower.

## One GPU

Run on 2026-12-26 before the nodes moved to the versions in `base.json`: driver 580.196.07, kernel 7.0.0-1027.

The bits are the same at 2,048, 3,672 and 4,096 rows. The second launch of the three kernels costs this much a layer:

| Rows | Index width | One piece | Two halves | Cost |
|---:|---:|---:|---:|---:|
| 3,672 | 0 | 5.385 ms | 5.704 ms | +0.319 ms |
| 3,672 | 512 | 7.305 ms | 8.112 ms | +0.807 ms |
| 4,096 | 0 | 5.978 ms | 6.089 ms | +0.110 ms |
| 4,096 | 512 | 8.072 ms | 8.193 ms | +0.121 ms |

A first run stopped at the second row of this table with an unusable clock (6.8% between two readings of the same case). `runs/one-gpu.json` has both. The bit test and the timing ran as one file; we split it afterwards and have not rerun the two parts.

In the image, with the changed files in place and `test_time.py` copied next to the test as `test_attention_split_time.py`, from `packages/spark_ds41`:

```
TILELANG_CACHE_DIR=/tmp/tilelang VLLM_DS41_KERNEL_BACKEND=tilelang \
  python3 -m pytest -q -s -p no:cacheprovider tests/kernels/attention/test_prompt_attention_split.py tests/kernels/attention/test_attention_split_time.py
```

## Eight nodes

Both arms ran with the even expert split. B also carried a second change in the same boots, a dense copy of the down projection tail (`2026-12-26-tp8-dense-down-tail`). Only decode kernels of up to 768 rows read that copy. We conclude that from the code; we did not measure the two apart, so the gains in this section are those of both together. "The change alone" below measures this one. Beside eight streams the decode steps do read it; there we compare only the answers and claim no gain.

One request at a time, seeded random words, every prompt cold through a new `cache_salt`, the same texts in every boot: 15 of about 29k tokens, 15 of about 32k and 6 of about 130k. We used `client.py` here, not Sonar, so compare the two arms and not these rates with yours. Once per boot, on the first node, after a warm-up prompt and the decode check, with nothing else on the server:

```
python3 client.py --url http://127.0.0.1:PORT --model SERVED_NAME --out A1.json
```

It holds the seeds, the word list and the request parameters, and it also makes the prompts of exact lengths and the prompt beside eight streams. It is an English copy of the script we ran: against a stand-in server both send the model the same 81 requests and write the same hashes. The decode check at 8, 16 and 32 streams used another script, which is not here.

It differs from the script we ran in three ways:

- It counts tokens with thinking off, as the requests are sent. The script we ran sent that setting to `/tokenize` only for the prompts of exact lengths. Our server has thinking off by default, so the recorded lengths are right: a recount with the model's tokenizer gives all 36 lengths in `runs/trial.json`. On a server without that default the old count is 26 tokens too high, and 30 of the 36 texts come out different.
- `--out` must name a new file. The script we ran replaced an old one.
- The file is saved as the run goes on. `complete` in it is false until every check has passed, and what stops a run is kept as `error`.

Median time to the first token in ms of the first trial, with both changes in B, boot order B1 A1 A2 B2 B3 A3:

| Prompt | A1 / A2 / A3 | B1 / B2 / B3 | Faster | One boot's deviation, pooled | Every B faster than every A |
|---|---:|---:|---:|---:|---|
| 29k | 1441.5 / 1449.1 / 1433.9 | 1421.9 / 1403.6 / 1402.5 | 2.96% | 0.66% | yes |
| 32k | 1630.7 / 1625.6 / 1608.7 | 1609.1 / 1587.7 / 1578.1 | 1.76% | **0.87%** | **no** (1609.1 and 1608.7) |
| 130k | 6090.2 / 6106.2 / 6096.8 | 5908.0 / 5917.0 / 5894.2 | 2.88% | 0.17% | yes |

"Faster" is the median over the texts, so it differs a little from the medians in the row. All nine B-A pairs, taken in boot order, are positive.

Two more A2 boots were thrown away because another GPU job ran during them. Their answers are the same as in the six boots. `runs/discarded.json` has their medians, answer hashes and the two readings beside eight streams; the single first-token times are lost, because our script overwrote them when it repeated the boot.

## The change alone

The first trial had two changes in B. On 2026-12-27 we ran this one without the dense down tail: A is the even expert split, B adds `model/attention.py`, `model/kernels.py` and `tilelang/wo.py` of this change and nothing else. Same texts, same client, boot order A1 B1 B2 A2, no decode check. Both arms had `min_tokens` at 8,192, and 4,096 in the first trial. It makes no difference here: every chunk of these prompts is longer than 8,192 tokens.

Only 130k decides, and we wrote that down before the run: at least 1.5% faster, both B boots faster than both A boots, two boots of one arm at most 1.0% apart, the same answers everywhere. In the first trial boots differed by more than 1.0% at 29k and 32k, so we did not expect a verdict there and report those two without one.

| Prompt | A1 / A2 | B1 / B2 | Faster, text by text | From the medians shown | A boots apart | B boots apart | Every B faster than every A |
|---|---:|---:|---:|---:|---:|---:|---|
| 29k | 1434.9 / 1430.8 | 1396.3 / 1400.7 | 3.08% | 2.40% | 0.29% | 0.31% | yes |
| 32k | 1636.4 / 1625.5 | 1565.1 / 1573.1 | 3.36% | 3.79% | 0.67% | 0.51% | yes |
| 130k | 6122.9 / 6081.9 | 5886.5 / 5888.0 | 3.67% | 3.53% | 0.67% | 0.03% | yes |

"Text by text" is the mark, as in the first trial: for each text the two B readings against the two A readings, then the median over the 15, 15 and 6 texts. "From the medians" compares the medians in the row. The two differ because single readings scatter by a few percent from text to text; at 29k and 32k they are off in opposite directions.

**All of the gain comes from this change, as far as we can see.** The first trial gave 2.96%, 1.76% and 2.88% text by text for both changes together, this one 3.08%, 3.36% and 3.67% without the dense down tail. The trials ran at different times, so the differences between them are not a measurement. But nothing here points to a gain from the dense down tail on these prompts, which is what the code says.

**130k meets every mark.** The four pairs of boots give 3.2 to 3.9%. 29k and 32k would have met the marks of the first trial too this time, but we had said they would not count.

`runs/attention-alone.json` has every reading. One embedding request of another job ran during B1.

## A check in production that did not confirm it

On 2026-12-27 at 17:52 we started our production engine with this change and compared it with the boot right before it. Both are candidate-90 with the even expert split, your scheduler and `min_tokens` 4,096. One boot an arm and one reading a text. The three texts have about 130k tokens too, but they are not the six of the trials.

| | Without | With | |
|---|---:|---:|---|
| 130k alone, three texts | 5.968 / 6.029 / 6.084 s | 5.925 / 6.031 / 5.986 s | **0.7% faster** (0.7, 0.0 and 1.6) |
| 130k beside eight streams, the same texts | 7.908 / 8.266 / 8.024 s | 7.805 / 8.048 / 7.792 s | 2.6% faster (1.3, 2.6 and 2.9) |
| Eight streams before each document, tokens/s together | 382 / 381 / 376 | 369 / 359 / 378 | **3.0% slower** |
| Eight streams over the whole run with new parts of 3,000 to 24,000 tokens | 229 | 231 | 1.0% faster |
| First token of those new parts, seven sizes | | | 3.4% faster to 0.5% slower |

The answers are the same. The engine finished the same number of requests in both boots, 107. Before the check we had asked for at least 1.5% on the lone prompt and streams at most 2% slower. Both bold rows miss that, so we took the change out again.

**This is below everything in the trials.** Take any of their five boots with the change against any of the five without it, and only the first three texts: the 25 pairs give 1.9 to 4.6%. They share ten boots and the same three texts, and single readings are sometimes 4 to 5% slow, so bad luck is possible but not likely. The boot without the change was not unusually fast either. Five other boots without it read the first text of the check in 5.99 to 6.05 s, and this one took 5.97 s.

**The slow streams did not last.** Of 18 such readings in six boots without the change, 17 are between 376 and 383 tokens/s and one is 353. Later in the same boot the streams wrote at 376 and 384 tokens/s with nothing beside them, against 372 and 383 without the change. In the decode check of the first trial, with both changes in B, the streams were not slower either: at 8 streams 385 / 385 / 382 tokens/s without and 386 / 386 / 388 with. Both misses fall in about the first 100 s of the check. Perhaps the engine had not settled yet, but the boot before had the same schedule, and we can not show it.

What we know to differ from the trials: the texts, 130k prompts one after another instead of between shorter ones, and the scheduler. The trials had ours from #1522, which does nothing for a lone prompt. `runs/production-check.json` has every reading.

To make the prompts again: the three texts are the first documents of `client.py` in `2026-12-26-prefill-two-steps-a-pause` at `21238aa8` (#1522, seeds 940000 to 940002), each read once alone after a warm-up and then once beside its eight streams, and the new parts are `client.py --history 39820` of `2026-12-27-tp8-pause-threshold` at `c86bc89f` (#1527). We ran them from our own script, which is not here.

## A third trial, with the streams

Six boots in the night from 2026-12-27 to 28, in the order B1 A1 A2 B2 B3 A3. A is candidate-90 with the even expert split, your scheduler and `min_tokens` 4,096, B adds this change. Each boot has three parts: the readings of the production check right after the start, then the streams, then 12 prompts of about 130k tokens, one at a time. Six of those texts are the ones of the first two trials, three are those of the production check and three are new (seeds 950000 to 950002).

**The marks, set before the trial:**

- 130k: at least 1.5% faster text by text, and every B boot faster than every A boot.
- Streams: at most 0.75% slower at 8 and at 32, mean of the boots.
- Boots of one arm: at most 1.5% apart at 130k and 2.5% for the streams, else no verdict for that part. We had first written 1.0 and 1.5%. We widened them before the trial, because in a simulation on our earlier readings those limits left one trial in four without a verdict from noise alone.
- The same answers. The change passes only if both parts do.

| | A1 / A2 / A3 | B1 / B2 / B3 | | A boots apart | B boots apart | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 130k alone, median of 12 texts | 6.107 / 6.102 / 6.113 s | 5.942 / 5.881 / 5.918 s | **3.43% faster** | 0.18% | 1.04% | yes |
| 8 streams, tokens/s together | 377.2 / 378.5 / 380.0 | 366.6 / 379.3 / 382.7 | 0.63% slower | 0.74% | **4.39%** | **none** |
| 32 streams, tokens/s together | 659.3 / 657.3 / 658.9 | 657.8 / 658.2 / 654.3 | 0.26% slower | 0.30% | 0.60% | within the mark |

**130k passes.** All 12 texts are faster, by 0.5 to 5.6%, and each of the nine pairs of boots gives 2.6 to 3.9%. With the first limit of 1.0% this part would have had no verdict, because the B boots are 1.04% apart.

**The streams have no verdict, and so the trial has none.** B1 wrote at 366.6 tokens/s with eight streams, the other five boots between 377 and 383. Its slow rounds are spread over the whole measurement, not only at the start. We do not know the reason. The boot stays in the mean.

**Right after the start** we had set no mark. The lone prompts were 3.5% faster (the three texts of the production check; minutes later the same three gave 2.0%), and the prompts beside eight streams 2.7%. The streams wrote 1.3% slower before those prompts, with one B reading of 346 tokens/s among nine, and 1.9% faster while they were read. So the time since the start does not explain the 0.7% of the production check.

**An attempt earlier the same night was stopped.** After B1, A1 and A2 the engine had other requests during B2. The three complete boots do not count for the trial: 5.928 s against 6.107 and 6.093 at 130k, 381.1 tokens/s against 381.6 and 381.9 with 8 streams, 655.8 against 660.2 and 658.0 with 32. The answers are the same as in the six boots.

The prompts come from the same text function as `client.py` here. The streams were 19 rounds of 8 and 7 rounds of 32 short questions, 400 tokens each at `T=0`; that script is not here, as in the first trial. `runs/third-trial.json` has every reading, the round times and what the stopped boot printed.

## Answers

The same in all ten boots of both trials: the prompts above, prompts of exactly 32,768, 28,672, 24,576 and 16,384 tokens, and a 130k prompt read while eight streams write, twice. The production check and the third trial also used other prompts; their answers are the same with and without the change.

## Memory

About 0.25 GiB a rank for longer during a prompt, computed, not measured.

## Not measured

Sonar, TP5 to TP7, and a client that disconnects during a prompt.

## For a reviewer

The stream join in `then_join` must come before the first wait on Half A's gather. Today nothing but the order of the calls says so.
