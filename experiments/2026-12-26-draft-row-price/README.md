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
