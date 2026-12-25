# Keep the experts that run together

**Status: not run with the engine.** Measured: missing experts in a replay on a laptop, and CPU time on a DGX Spark. Not measured: the time of the reads, tok/s, and whether the greedy output stays the same. Base commit: `408d19a2` (candidate-90).

## Hypothesis

A decode step misses fewer experts when the victim choice also knows which experts run together: about a fifth fewer on `tp1` with one stream. On `tp2` it is 3 to 9% fewer in the first 1,000 to 2,000 steps after a start, and more once the counts have grown.

## Intended delta

One variable: `expert_offload.pair_eviction`, off by default. `true` turns it on.

`GlobalExpertSlotPool` counts, per layer, how often each expert was used in the same step as another one or in the step after it. At every decode step it turns the counts into one weight per expert: an estimate of how much likelier than by chance the expert is while the experts of the layer's latest step are active. The victim choice multiplies the decayed use count (plus 0.05) by that weight. Experts of an earlier text tend to go first, even when they are still as warm.

Unchanged: the 128-step half-life, the least recently used half, the floor per layer, the distance to the next use, the rule for the read-ahead, and the victim choice during prefill. The read-ahead can still decide differently, because it sees other victims.

The experts of a step are loaded and computed as before. Draft proposals can change, because the draft layers share the pool and skip experts that are missing. The checked output should not change.

The table of weights is as wide as a layer of the main model, rounded up to a multiple of 16: 384 experts here. A layer with more experts than that goes by the use count alone, and so does every layer of a pool with more than 1,024 experts per layer.

It costs 12 MiB of host memory for 40 layers, and CPU time (below).

## Replay

`replay.py` runs recorded routes of DeepSeek-V4.1-Flash-1214 through this repository's own `GlobalExpertSlotPool` and `_reader.c`: which experts each decode step used in each layer, recorded with [ds41-fast](https://github.com/knapcio/ds41-fast). It starts every arm from the bundled hotlist and counts the missing experts. Nothing is read. The recordings are not in this repository; `replay.py` describes their format, and `runs/recordings.txt` has their checksums, shapes and settings. A repeat gives the same numbers. Every row is in `runs/misses.txt`.

```sh
PYTHONPATH=packages/spark_ds41 python3 experiments/2026-12-25-pair-eviction/replay.py RECORDINGS
```

Missing experts per decode step, 40 layers. The first two rows are one recording, so these are five recordings and three mixes of them:

| Recording | 5,288 slots, off | on | | 10,240 slots, off | on | |
|---|---:|---:|---:|---:|---:|---:|
| Benchmark prompts, all | 52.5 | 41.7 | -21% | 7.9 | 7.2 | -9% |
| of these, the prose | 38.1 | 30.9 | -19% | 4.9 | 4.8 | -3% |
| Long chat 1 | 68.9 | 54.6 | -21% | 16.6 | 16.2 | -3% |
| Long chat 2 | 78.3 | 65.1 | -17% | 17.5 | 16.8 | -4% |
| 16 chats in a row, 1 | 51.0 | 41.0 | -20% | 12.3 | 11.3 | -8% |
| 16 chats in a row, 2 | 69.0 | 54.9 | -20% | 17.2 | 16.2 | -6% |
| Two streams (long chats 1 and 2) | 188.4 | 151.9 | -19% | 37.0 | 32.7 | -12% |
| Four streams (and the 16 chats) | 424.7 | 397.5 | -6% | 89.0 | 75.4 | -15% |
| Eight streams (the four, each twice) | 1004.6 | 1037.6 | +3% | 196.5 | 165.5 | -16% |

Steps at the start that ran but are not counted: 30 for the prose, 87 to 180 (a tenth) for the other recordings, 100 for the streams.

Eight streams at 5,288 slots are worse with the setting on. A step then uses about 3,450 experts, more than the older half of the pool holds. `tp1` runs at most four streams.

The counts start at zero at every start, and the gain grows with them. The first 120 steps, all counted: 0 to 1% fewer misses at 5,288 slots, and between 2% fewer and 3% more at 10,240. After 3,555 to 4,478 steps of the other recordings, 870 steps, all counted:

| Recording | 5,288 slots, off | on | | 10,240 slots, off | on | |
|---|---:|---:|---:|---:|---:|---:|
| Long chat 1 | 66.5 | 51.8 | -22% | 14.3 | 12.1 | -15% |
| Long chat 2 | 74.0 | 58.2 | -21% | 16.0 | 12.8 | -20% |
| 16 chats in a row, 1 | 54.0 | 40.1 | -26% | 13.0 | 10.2 | -22% |

### Simulated rejected drafts

The recordings above do not say which rows were rejected drafts. This part simulates them, from the routes of every token of three texts: up to three drafts a step, each accepted with a chance of 60%. A rejected row takes its routes from an earlier place of the text, where the same token was followed by a different one. The pool's own rollback runs. Only layers 0 to 19 were recorded, so the pools have half the slots. The first 250 steps are not counted:

| Text | 2,644 slots, off | on | | 5,120 slots, off | on | |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 48.8 | 46.0 | -6% | 8.7 | 8.2 | -6% |
| Code | 30.0 | 29.9 | 0% | 3.3 | 2.9 | -12% |
| Chat | 48.4 | 45.4 | -6% | 8.9 | 8.1 | -8% |

The replay leaves out the read-ahead, the runner-up credit, prefills and the DSpark experts. Any of them can make the gain smaller.

## CPU time

The same replay on a DGX Spark: one process, no engine, no reads, no GPU, GCC 13.3 (the loop that is now `replay.py RECORDINGS cpu`; the commands are in `runs/cpu-commands.txt`). Milliseconds of routing and victim choice per decode step, all 40 layers together. Mean of two runs, order off, on, on, off; every run is in `runs/cpu.txt`:

| | One stream, benchmark prompts | One stream, long chat 1 | Four streams | Eight streams |
|---|---:|---:|---:|---:|
| Experts per layer | 15 | 14 | 47 | 86 |
| 5,288 slots, off | 1.42 | 1.62 | 3.09 | 4.30 |
| 5,288 slots, on | 1.62 | 1.78 | 3.52 | 5.05 |
| 5,288 slots, more | 0.20 | 0.16 | 0.43 | 0.75 |
| 10,240 slots, off | 0.92 | 1.29 | 3.06 | 4.22 |
| 10,240 slots, on | 1.15 | 1.58 | 3.64 | 5.10 |
| 10,240 slots, more | 0.22 | 0.29 | 0.58 | 0.88 |

Pinned to a Cortex-A725 core, the update of the weights takes a bit more than twice as long as on a Cortex-X925. One step in 4,096 halves the counts: 2.4 ms with eight streams on the X925.

So with one stream the setting has to save more than 0.16 to 0.29 ms of reads per step. It may not do so at 10,240 slots until the counts have grown, where it saves one expert per step or less, and for code at 2,644 slots, where the simulated drafts left no gain.

## Quality and safety gates

- Greedy output must be the same with the setting on and off. **Not run.**
- `test_pair_gain_is_the_same_in_c_and_python`: the C function and the Python fallback gave the same bits in 102,600 layer steps with GCC 13.3 on aarch64 and the flags of `_native.py`. Other builds were not checked.

## Workloads

`tp1` and `tp2-direct`, setting off and on, two boots each: `prose-c1`, `code-c1`, `c4`, and a long chat of several turns. Let the server answer a few thousand tokens first: the counts start at zero and say little until then. The pool's `timing_summary()` counts the misses of prefills too. So after that warm-up, take it at the start and at the end of a stretch of decode only, and compare the differences of `misses` and `host_route_evict_ns` next to tok/s.

## Acceptance criteria

At least 5% fewer misses during decode on `tp1` `prose-c1`, and no workload slower than the spread between boots.

## Conclusion

Open. The replay says that it is worth a run on `tp1`, and on `tp2-direct` after a warm-up.
