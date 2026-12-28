# Sixteen requests at a time on one Spark

**Status: measured, 2026-12-28; dropped (keep 8 seats).** Base commit: `13490b6d917` (candidate-91 r6). Shapes measured: `tp1` (64 KiB-page kernel on `dgx3`) and `tp1-4k` (4 KiB-page kernel on `sp6` / `spark-0014`).

One Spark runs 8 requests at a time (`experiments/2026-12-26-one-spark-seats`), so of sixteen that arrive together eight wait until an answer is done. The drive limits the total speed there, so more requests at a time should share it rather than add to it.

**One variable:** `sizing.max_num_seqs` 8 (`seats-8.json`, `max_num_batched_tokens = 32816`, `global_slots = 5472`) to 16 (`seats-16.json`, `max_num_batched_tokens = 32864`, `global_slots = 5424`). The token budget grows by 48 rows, which keeps the 32,768-token prompt chunk, and 48 slots pay for the graphs of the larger steps (`1..96` rows vs `1..48`).

## What was measured

Four fresh `--empty-kv-cache` boots in `A1 -> B1 -> B2 -> A2` order on both 64 KiB pages (`dgx3`, `7.0.0-1027-nvidia-64k` + `memory-saver 0.4.2`) and 4 KiB pages (`sp6` / `spark-0014`, `7.0.0-1027-nvidia`). Temperature 0, 256 output tokens per request (`ignore_eos = true`):

- one and four requests, prose and code: what the 48 slots and larger graph set cost;
- eight requests, prose and code;
- sixteen requests, half prose and half code (`mixed-c16`): total speed, NVMe bytes read, and average time to finish;
- a 64-token short question arriving 15 s after eight 600-token answers have started (`behind`).

**Pass rule:** total speed at sixteen is not lower, one and four requests lose less than 1%, and the short question gains more than the sixteen lose in average time to finish.

## Commands

```bash
bin/spark --cluster-config experiments/2026-12-28-one-spark-16-seats/seats-8.json cluster start --replace --apply
python3 experiments/2026-12-28-one-spark-16-seats/client.py http://127.0.0.1:8000 OUT/client.json c1,c4,c8,c16,behind
bin/spark --cluster-config experiments/2026-12-28-one-spark-16-seats/seats-8.json cluster stop --apply
```

(On 4 KiB `sp6`, an ephemeral `host.display_carveout_weights = false` + `7.0.0-1027-nvidia` 4 KiB overlay over `seats-8.json` and `seats-16.json` was used so both arms ran with identical 4 KiB kernel settings.)

## Results

Every temperature-0 request (`61/61` outputs across all groups per boot, `0` errors) matched by SHA-256 across all four boots on each node.

### 64 KiB-page kernel (`dgx3`, `7.0.0-1027-nvidia-64k` + `memory-saver 0.4.2`)

| Boot | Arm | `prose-c1` | `code-c1` | `prose-c4` | `code-c4` | `prose-c8` | `code-c8` | `mixed-c16` (tok/s) | `mixed-c16` avg finish (s) | `mixed-c16` NVMe (GB) | `behind` short TTFT / finish (s) | Lowest `MemAvailable` (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `seats-8-64k-1` | 8 seats (`5,472` slots) | 17.53 | 21.60 | 26.99 | 29.37 | 25.98 | 22.49 | **15.05** | **198.92** | 3,302.0 | 208.97 / 249.02 | 6.59 |
| `seats-16-64k-1` | 16 seats (`5,424` slots) | 17.56 | 21.34 | 26.37 | 28.55 | 25.27 | 22.83 | 14.40 | 268.55 | 3,530.5 | 3.63 / 35.83 | 7.12 |
| `seats-16-64k-2` | 16 seats (`5,424` slots) | 17.50 | 21.43 | 26.50 | 29.03 | 24.55 | 21.60 | 13.92 | 281.08 | 3,648.8 | 3.17 / 38.25 | 7.36 |
| `seats-8-64k-2` | 8 seats (`5,472` slots) | 17.59 | 21.61 | 26.83 | 29.70 | 25.93 | 22.56 | **14.80** | **201.43** | 3,379.3 | 209.45 / 246.37 | 7.26 |
| **2-boot mean change** | **16 vs 8 seats** | **-0.17%** | **-1.02%** | **-1.77%** | **-2.52%** | **-4.03%** | **-1.38%** | **-5.13%** | **+74.64 s (+37.3%)** | **+249.0 GB (+7.5%)** | **-205.81 / -210.66 s** | — |

### 4 KiB-page kernel (`sp6` / `spark-0014`, `7.0.0-1027-nvidia`)

| Boot | Arm | `prose-c1` | `code-c1` | `prose-c4` | `code-c4` | `prose-c8` | `code-c8` | `mixed-c16` (tok/s) | `mixed-c16` avg finish (s) | `mixed-c16` NVMe (GB) | `behind` short TTFT / finish (s) | Lowest `MemAvailable` (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `seats-8-1` | 8 seats (`5,472` slots) | 17.12 | 21.36 | 26.29 | 29.76 | 25.47 | 22.96 | **14.84** | **200.69** | 3,413.9 | 205.86 / 245.14 | 4.34 |
| `seats-16-1` | 16 seats (`5,424` slots) | 17.19 | 21.13 | 26.01 | 28.86 | 25.11 | 21.98 | 14.70 | 262.95 | 3,483.4 | 3.28 / 35.75 | 4.03 |
| `seats-16-2` | 16 seats (`5,424` slots) | 17.05 | 21.22 | 25.77 | 29.36 | 25.02 | 22.30 | 14.71 | 261.15 | 3,481.0 | 3.35 / 35.37 | 4.45 |
| `seats-8-2` | 8 seats (`5,472` slots) | 17.09 | 21.33 | 26.15 | 28.58 | 25.64 | 22.50 | **15.23** | **195.56** | 3,296.7 | 204.86 / 239.47 | 4.22 |
| **2-boot mean change** | **16 vs 8 seats** | **+0.09%** | **-0.80%** | **-1.26%** | **-0.21%** | **-1.92%** | **-2.60%** | **-2.19%** | **+63.93 s (+32.3%)** | **+126.9 GB (+3.8%)** | **-202.05 / -206.75 s** | — |

## Conclusion

**Dropped; keep `max_num_seqs = 8` on `tp1` and `tp1-4k`.** Running 16 concurrent decode sequences on one Spark activates far more distinct experts per step than the 5,424-slot pool can retain without thrashing, reading `+127..+249 GB` more from NVMe during `mixed-c16`, reducing total `mixed-c16` throughput by `-5.13%` on 64 KiB and `-2.19%` on 4 KiB, slowing `prose-c4` / `code-c4` by `-1.26%..-2.52%` (past the `< 1%` threshold), and lengthening every stream's average completion time in a 16-request burst by `+63.9..+74.6 s`. While a ninth short question behind eight 600-token streams gets an immediate seat (`35.6–37.0 s` vs `242.3–247.7 s`), `seats-16` fails two of the three pass rules (`mixed-c16` throughput and `c1`/`c4` non-regression).
