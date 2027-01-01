# Short repeats in the original capacity sweep

The [capacity plan](../2027-01-01-saved-end-capacity/README.md) fixes the
workload and launch commands. All runs used the original linear check for
duplicate saves. These results precede the new indexes.

The [reduction](results/capacity.json) keeps all sixteen runs, per-boot metrics,
input and reference hashes, scored checks and discrepancies from the
[paired comparison](../2027-01-01-saved-end-capacity/compare.py) on
`689241feae1`. Every row below is first / second boot. The two middle
columns measure aggregate generated tokens per second on returning rounds
and total energy on all four boards for the capacity workload. The last two
columns show the first-token means for 96 exact repeats and 96 new suffixes
with a shared opening. All latency columns are in milliseconds. Chat p99 is
the worst of the three chat mixes. See the [request-group report](results/arrivals.txt)
for the first and last token counts at each tolerance.

| Ends | Chat mean | Chat p99 | Tokens/s | kJ | Short repeat | New suffix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 256 | 539.7 / 534.6 | 842.5 / 831.6 | 126.7 / 126.8 | 128.5 / 128.6 | 88.3 / 87.3 | 160.4 / 158.3 |
| 256 | 531.0 / 534.9 | 783.1 / 785.2 | 127.1 / 127.0 | 128.9 / 129.6 | 64.8 / 65.1 | 149.4 / 178.1 |
| 1024 | 428.3 / 421.3 | 754.5 / 715.8 | 148.5 / 149.0 | 119.3 / 118.5 | 85.9 / 67.7 | 146.5 / 152.1 |
| 1152 | 417.2 / 412.2 | 733.1 / 656.7 | 151.6 / 152.7 | 117.7 / 117.3 | 68.0 / 68.4 | 147.4 / 147.1 |
| 1664 | 394.2 / 394.0 | 620.2 / 688.9 | 161.4 / 161.1 | 114.1 / 113.9 | 65.4 / 88.9 | 178.7 / 145.3 |
| 2048 | 380.0 / 385.8 | 615.5 / 710.1 | 164.3 / 163.6 | 112.4 / 112.5 | 88.1 / 91.6 | 143.2 / 150.3 |
| 2304 | 383.1 / 381.0 | 650.7 / 655.8 | 165.6 / 164.9 | 111.3 / 111.9 | 68.5 / 68.8 | 177.2 / 141.7 |
| 4096 | 382.1 / 385.1 | 662.2 / 690.0 | 164.9 / 163.8 | 111.9 / 112.1 | 74.3 / 98.1 | 184.8 / 144.9 |

All boots used identical inputs and agreed on fresh and donor responses.
The original candidate failed 14 edited-question checks per boot, including
three immediate changes, three after about 80 intervening requests and eight
on the separate age test. All are the late edits. This is why the combined
reference check across the original and the repaired variants is false.
Every repaired boot passed those checks. Each arm repeated its own scored
responses and aged responses, including both failed original runs. None
had swap growth. The lowest observed free memory was 11.28 GiB.

The 2,048 and 2,304 chat latencies overlap between boots. The larger one
uses about 0.9 kJ less on average across the entire workload. It also took
less time to finish the short repeats, which contributes to that difference.
There is no clear gain in mean chat latency beyond 2,048. Neither unindexed
arm clears the short-repeat comparison with the repaired 256 control.

## The reversal

Across 1,536 short repeat requests all hits reached position 228 of 231
and output text digests agreed. Preemptions were zero. First-token groups
have the same sizes whether successive responses are separated by a gap
of 2, 5 or 10 ms. Sonar refills one of its four threads as soon as its
request completes. A wave of two requests can therefore lead to another
wave of two for the rest of the run.

* Both 2,304 boots and both repaired 256 boots returned 24 groups of four.
  Each proposed 192 draft tokens. With the larger table, time after the
  first token grew from about 29 ms to 46 ms even in matched groups.
* At 2,048 the first boot began with three groups of four and then
  returned 42 pairs. Mean first-token time rose from 64.6 ms on the
  first 12 to 91.4 ms on the last 84. On the first split, requests
  started at 324.6, 325.1, 325.6 and 326.1 ms. The two pairs saw their
  first tokens at about 387 and 449 ms. This boot proposed 228 drafts.
  The second boot produced 24 singletons and 24 triples and proposed 214.
* At 1,024 and 1,664 each size produced a grouped boot and a split boot.
  Both original 256 boots split into singletons and triples. The original
  data show that different groupings can occur with one fixed capacity.
  The added draft work occurs after the first token. Engine step counts
  were not recorded for these original runs.

The scheduler's [controlled replays and CPU costs](README.md) separate
the timing effect of grouping from the work that scales with capacity.
The decision must also include the time to finish all four tokens. A
low time to first token alone can hide a slow duplicate save.
