# An even split of the routed experts on eight nodes

Base commit: `408d19a2` (candidate-90). One variable: the split of the routed experts. Measured on 2026-12-26 on eight DGX Sparks behind one switch; `base.json` has the profile and our site's settings, which are the same on both arms.

## Hypothesis

On TP8 the 2,304 expert columns are 4.5 blocks of 64 a rank. The stock layout pads to 320, so seven ranks compute 320 columns, one computes 64, and every layer waits for the seven. With 288 columns on every rank the two one-bit decode kernels have a tenth less work on the slowest rank.

## Marks, set before the first trial

- Pass: at least +1.5% output tok/s at 8 streams and +2% at 16 and 32.
- Valid only if two boots of one arm are within 1.5% and the rows per step of the arms within 3%.
- Then our own answer checks must be no worse than on the stock layout.

## One GPU

61 tests passed. The changed kernels give the bits of the kernels that compute the zeros. Time over a cold L2, random weights, 384 experts, median of 40:

| Rows | `w13` | `w2` | Both |
|---:|---:|---:|---:|
| 6 | -9.1% | 0.0% | -5.9% |
| 24 | -9.3% | +0.2% | -6.0% |
| 48 | -9.6% | +0.4% | -6.2% |
| 96 | -9.4% | +0.2% | -6.0% |
| 192 | -9.6% | -0.1% | -6.3% |

`w2` gains nothing: the zeros share memory sectors with the weights, so its reads stay the same. `runs/one-gpu.json` has the times.

In the image, with the changed files in place and `test_time.py` copied next to the test as `test_even_split_time.py`, from `packages/spark_ds41`:

```
TILELANG_CACHE_DIR=/tmp/tilelang VLLM_DS41_KERNEL_BACKEND=tilelang \
  python3 -m pytest -q -s -p no:cacheprovider tests/kernels/moe/test_even_expert_split.py tests/kernels/moe/test_even_split_time.py
```

## Eight nodes

Decode at 8, 16 and 32 streams: short prompts (code, SQL, JSON, letters, explanations; nine of the twelve not in English), thinking off, `temperature 0`, `ignore_eos`, exactly 400 output tokens each, 11, 8 and 5 rounds, about 95 to 105 s a point. The rate is all output tokens over the time of all rounds. In trial 1 the rounds were 8, 4 and 2, which was too short at 32 streams (41 s), so we made the runs longer and kept the marks. We used a small script of our own, not Sonar, so compare the two arms and not these rates with yours.

Boot order B, A, A, B, every arm from a new start. Output tok/s:

| Trial | Streams | A, two boots | B, two boots | Change | Largest gap between boots |
|---|---:|---:|---:|---:|---:|
| 1 | 8 | 365.5 / 365.0 | 379.4 / 375.5 | +3.34% | 1.0% |
| 1 | 16 | 491.2 / 496.6 | 508.2 / 507.2 | +2.79% | 1.1% |
| 1 | 32 | 621.9 / 622.0 | 644.1 / 656.9 | +4.59% | **2.0%** |
| 2 | 8 | 366.1 | 381.8 | | |
| 2 | 16 | 491.2 | 506.8 | | |
| 2 | 32 | 631.5 | **479.6** | | |
| 3 | 8 | 368.7 / 367.0 | 379.9 / 379.5 | **+3.22%** | 0.5% |
| 3 | 16 | 491.6 / 491.3 | 509.5 / 507.7 | **+3.49%** | 0.4% |
| 3 | 32 | 625.2 / 630.5 | 651.3 / 653.1 | **+3.88%** | 0.8% |

- **Trial 1 is unresolved:** the B boots differ by more than the mark at 32 streams.
- **Trial 2 is void.** Another GPU job ran on some nodes during B's last point, and one round took 54.9 s instead of 19.5. We stopped the engine during the second A boot, and the second B boot never ran.
- **Trial 3 passes.** We checked during every boot that the other job was idle.

Both boots of an arm gave the same answers.

## Memory

2.8 to 3.1 GiB more a rank, measured. Storage stays 320 columns, and the last rank is no longer trimmed to 128.

## Answers

The sum over the ranks is cut in other places, so the last bits of the output change, as they do between node counts. Answers alone and in batches agree (100 comparisons at `T=0`, none different).

`runs/checks.json` has one run of our own checks against one run on candidate-90 from the evening before. No check with right and wrong answers moves by more than chance, in either direction; they only notice a gap of about 6 in 40. One number there is against the change: **one stream wrote 115.7 tok/s against 122.2.** That reference had other settings (32 sequences, no scheduler overlay) and each side ran once, so it doesn't isolate the split. We have not measured one stream in A-B order. Please look at `c1`.

## Not measured

- One stream in A-B order, prompt speed, Sonar, and any shape other than TP8.
- Other settings of the constants this may shift, such as the L2 prefetch budgets.

## Tried and dropped

The same trick in the prompt kernel `w2_l2_ticket_band` (read and multiply 32 of the 64 tail columns) keeps the bits but was slower on one GPU: 4.842 to 4.934 ms at 8,192 rows and 23.188 to 23.309 ms at 32,768. It is not in this change.
