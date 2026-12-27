# Prompt attention in two halves past four ranks

Base commit: `408d19a2` (candidate-90). Measured on 2026-12-26 and 27 on eight DGX Sparks behind one switch. **Result: the same answers, 1.8 to 3.0% faster prompts, but unresolved by our own rule.**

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

Both arms ran with the even expert split. B also carried a second change in the same boots, a dense copy of the down projection tail (`2026-12-26-tp8-dense-down-tail`). Only decode kernels of up to 768 rows read that copy. We conclude that from the code; we did not measure the two apart, so the gains below are those of both together. Beside eight streams the decode steps do read it; there we compare only the answers and claim no gain.

One request at a time, seeded random words, every prompt cold through a new `cache_salt`, the same texts in every boot: 15 of about 29k tokens, 15 of about 32k and 6 of about 130k. We used `client.py` here, not Sonar, so compare the two arms and not these rates with yours. Once per boot, on the first node, after a warm-up prompt and the decode check, with nothing else on the server:

```
python3 client.py --url http://127.0.0.1:PORT --model SERVED_NAME --out A1.json
```

It holds the seeds, the word list and the request parameters, and it also makes the prompts of exact lengths and the prompt beside eight streams. It is an English copy of the script we ran: against a stand-in server both send the model the same 81 requests and write the same hashes. The decode check at 8, 16 and 32 streams used another script, which is not here.

It differs from the script we ran in three ways:

- It counts tokens with thinking off, as the requests are sent. The script we ran sent that setting to `/tokenize` only for the prompts of exact lengths. Our server has thinking off by default, so the recorded lengths are right: a recount with the model's tokenizer gives all 36 lengths in `runs/trial.json`. On a server without that default the old count is 26 tokens too high, and 30 of the 36 texts come out different.
- `--out` must name a new file. The script we ran replaced an old one.
- The file is saved as the run goes on. `complete` in it is false until every check has passed, and what stops a run is kept as `error`.

Median time to the first token in ms, boot order B1 A1 A2 B2 B3 A3:

| Prompt | A1 / A2 / A3 | B1 / B2 / B3 | Faster | One boot's deviation, pooled | Every B faster than every A |
|---|---:|---:|---:|---:|---|
| 29k | 1441.5 / 1449.1 / 1433.9 | 1421.9 / 1403.6 / 1402.5 | 2.96% | 0.66% | yes |
| 32k | 1630.7 / 1625.6 / 1608.7 | 1609.1 / 1587.7 / 1578.1 | 1.76% | **0.87%** | **no** (1609.1 and 1608.7) |
| 130k | 6090.2 / 6106.2 / 6096.8 | 5908.0 / 5917.0 / 5894.2 | 2.88% | 0.17% | yes |

"Faster" is the median over the texts, so it differs a little from the medians in the row. All nine B-A pairs, taken in boot order, are positive.

Two more A2 boots were thrown away because another GPU job ran during them. Their answers are the same as in the six boots. `runs/discarded.json` has their medians, answer hashes and the two readings beside eight streams; the single first-token times are lost, because our script overwrote them when it repeated the boot.

## Answers

The same in all six boots: the prompts above, prompts of exactly 32,768, 28,672, 24,576 and 16,384 tokens, and a 130k prompt read while eight streams write, twice.

## Memory

About 0.25 GiB a rank for longer during a prompt, computed, not measured.

## Not measured

Sonar, TP5 to TP7, and a client that disconnects during a prompt.

## For a reviewer

The stream join in `then_join` must come before the first wait on Half A's gather. Today nothing but the order of the calls says so.
