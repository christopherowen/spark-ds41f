## Measurements

The [receipts](results/runs.json) include per-request hashes, latencies, rates, host counters and all run identifiers. Only these test boots were counted. The drive temperature is the SMART reading converted from kelvins. Memory is the lowest available value sampled about every 250 ms. Swap includes prior use by the host.

| Arm | Start UTC | To ready (s) | Client (s) | Min GiB, launch / live | Peak swap, MiB | Drive °C, before / after | Errors | Matches to first |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| trace-1 | 19:34:52 | 124.6 | 236.6 | 3.30 / 3.80 | 249.6 | 48 / 56 | 0 | 10/10 |
| trace-2 | 19:42:07 | 73.4 | 236.8 | 3.28 / 3.94 | 258.5 | 48 / 57 | 0 | 10/10 |
