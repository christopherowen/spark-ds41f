# What a draft row costs on one Spark

Base commit: `2f39ac73742` (`exp/2026-12-26-prompt-memory-slots`), profile
`experiments/2026-12-26-prompt-memory-slots/tp1.json`.

The engine verifies a draft while its chance of being accepted is worth its row's share of the step.
On `tp1` that price is fitted while serving, from the time of each step and its rows.

## Measurement

A boot with random drafts (`exp/2026-12-26-draft-price-data`, `19829aa390c`, sp7, base profile of the
read options): one stream's cutoff times 0.4, 1 or 1.7, several streams' budget times 0, 0.4, 0.7 or
1, and a log line per step. Least squares over the steps, `runs/price-p1.txt`:

| | fixed, ms | per live row, ms | per live row, MiB | row / fixed | the engine's price |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 stream, 2,254 steps | 62.9 ± 1.2 | 25.9 ± 0.3 | 366 | 0.41 | 0.42 |
| 4 streams, 491 steps | 38.7 ± 7.2 | 29.5 ± 0.7 | 375 | 0.76 | 0.29 |

At four streams the price rises with the rows: 187 ms at 4 live rows, 270 at 7 to 8, 430 at 12 to
16 and 666 at 17 to 24. Up to 8 rows a row costs 0.4 of the fixed part, as with one stream. The
drafts of one step do not make the next one slower (0 to 2 ms per row).

Three things made a row look cheaper than it is with several streams:

- the fit counted the rows laid out, also those that the device had marked dead, which read nothing;
- rows past the 16th and the 32nd were priced at 65% and 50%. They share a tile on the GPU, but here
  the drive sets the time, and each row reads experts of its own;
- the cutoff stopped at 0.25, the highest value measured on shapes without missing experts. The
  break-even here is about 0.6.

## Change

With the fitted price (one Spark with expert slots): the fit counts live rows for any number of
streams, every row costs the same, and the cutoff has no cap. The fit starts at 0.38. Other shapes
do not use the fitted price and are unchanged.

## Runs

The client and groups of `experiments/2026-12-26-prompt-memory-slots`, 256 output tokens per prompt,
temperature 0. Before: `slots-s1` and `slots-s2` there. Price: `76e761076a0`, `tp1.json`, boots
`row-price-r1` and `row-price-r2` (sp5).

| | before s1, s2 | price r1, r2 | |
| --- | ---: | ---: | ---: |
| prose, 1 stream, tok/s | 17.08, 17.10 | 17.04, 17.20 | +0.2% |
| code, 1 stream | 22.19, 22.06 | 22.04, 22.27 | +0.1% |
| prose, 4 streams | 26.55, 26.45 | 26.92, 26.96 | +1.7% |
| code, 4 streams | 26.27, 26.38 | 26.91, 27.25 | +2.9% |
| step, prose 4, ms | 264, 266 | 224, 223 | -16% |
| step, code 4, ms | 488, 466 | 379, 370 | -21% |
| drafts per request and step, prose 4 | 1.00, 1.04 | 0.56, 0.56 | |
| of them accepted, prose 4 | 75%, 73% | 90%, 90% | |
| read per token, prose 4 | 441, 444 MB | 418, 419 MB | -5.4% |

All 32 answers are the same on both boots.

## Laying out more drafts than the last step asked for

The budget of a step comes from the confidences of the step before; the device then cuts by the
step's own. `exp/2026-12-26-draft-row-layout` (`4fb4e239318`) lays out every draft that reaches half
the cutoff, as a dead row reads nothing. One boot, `row-layout-l1` (sp8): prose at 4 streams 27.11,
code at 4 streams 26.64 tok/s, one stream unchanged. Against the price alone
that is +0.6% and -1.6%, which is no difference on one boot. Not kept.

## Together with 32K prompt chunks (`tp1-32k.json`)

`combined-c1` (sp8, `455d7bf5afa`, 5,400 slots) and `combined-c2` (sp5, `069b9e1fd6d`, 5,370 slots),
against the read options' `final-f1` and `final-f2`:

| | base f1, f2 | combined c1, c2 | |
| --- | ---: | ---: | ---: |
| prose, 1 stream, tok/s | 16.84, 16.77 | 16.89, 16.94 | +0.7% |
| code, 1 stream | 21.61, 21.51 | 21.77, 21.84 | +1.1% |
| prose, 4 streams | 25.78, 25.59 | 26.12, 26.12 | +1.7% |
| code, 4 streams | 24.88, 24.54 | 26.20, 26.34 | +6.3% |
| 26,144 tokens, first token | 18.6 s | 15.47, 15.38 s | -17% |
| 116,869 tokens | 49.59, 49.74 s | 42.74, 42.96 s | -14% |
| 112,384 tokens, next | 46.03, 46.16 s | 41.75, 41.53 s | -10% |

All answers are the same. 16K chunks leave room for 150 more slots and decode 1 to 3% faster
(`row-price-r1`, `-r2`), but read long prompts slower. The combined profile is the one to keep.

Decode after the long prompts, one pass each. `chunks32-k1` holds 5,400 slots and lost the last 400;
`combined-c2` got them back (no warning, 3.19 GiB available at the least):

| tok/s | slots lost | slots back |
| --- | ---: | ---: |
| prose, 1 stream | 16.98 | 17.77 |
| code, 1 stream | 21.48 | 22.80 |
| prose, 4 streams | 23.55 | 27.05 |
| code, 4 streams | 22.89 | 26.33 |

`chunks32-k1` ran without the row price, which is worth 2 to 3% at four streams and nothing at one.
The prompts of this pass ran before on the same boot, so compare the two columns, not either one with
the table above.

## Conclusion

Keep the price: +1.7 and +2.9% at four streams with the same answers, one stream unchanged. Not
promoted.
