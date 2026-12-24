# candidate-90

**Status: building.** Base commit: `c815a3bfd1a` (`main`, candidate-89 plus documentation and doctor changes). Image: `spark-ds41f:exp-candidate-90-r10e`, twelve pure-TP shapes, each with a `-dev` twin.

## Changes since candidate-89

1. **1-bit W13 kernel.** The 2-stage kernel now runs only at one row. The 3-stage kernel runs from two rows up, where candidate-89 went back to the 2-stage one at 16.
2. **Prefill scheduling.** A step looks 64 waiting requests deep instead of 16. A chunk keeps every second pause when more than two step budgets of uncached prompt tokens wait behind it, and every fourth when more than four do.
3. **Engram row cache.** Each rank sizes it from free memory when its first table opens: 262,144 to 4,194,304 rows a table (0.13 to 2.13 GiB over both tables). `SPARK_DS41F_ENGRAM_CACHE_ROWS` sets a number instead.
4. **Kernel compile on a cold boot.** One process pool traces and compiles the missing kernels, with a process for each core but the RDMA proxy's (13 on a GB10) or as many as free memory holds. Before, the serving process traced every kernel for two compile processes (`MAX_JOBS=2`). The post-update kernel is written so that it compiles in 18 s instead of 117 s, and verification kernels are declared only for the dtypes the runner launches.
5. **vLLM `0059`.** `reasoning_content` is sent beside `reasoning`. A tool call cut off by `max_tokens` ends with `finish_reason: "length"` instead of an HTTP 500.

All five leave the model's arithmetic unchanged.

## Engram cache reserve

The cache is taken before the drafter, the KV cache, the workspace and the graphs, so its size must leave room for all of them. The startup guard stops an engine below 5 GiB. `MemAvailable` in GiB, sampled four times a second on cold boots of this candidate; "at opening" includes the memory the loader still holds back at that point and frees soon after:

| Shape, rank | At opening | Cache | KV cache | Lowest | Needed for the rest |
|---|---:|---:|---:|---:|---:|
| `tp3-switched`, 0 | 19.4 | 0.13 | 3.75 | 7.33 | 8.2 |
| `tp3-switched`, 1 | 19.9 | 0.27 | 3.75 | 8.42 | 7.5 |
| `tp3-switched`, 2 | 19.9 | 0.53 | 3.75 | 6.13 | 9.5 |
| `tp4-switched`, 0 | 40.2 | 0.13 | 16.50 | 11.46 | 12.1 |
| `tp4-switched`, 1 | 41.7 | 2.13 | 16.50 | 10.50 | 12.6 |
| `tp4-switched`, 2 | 41.0 | 0.13 | 16.50 | 12.33 | 12.0 |
| `tp4-switched`, 3 | 41.7 | 0.13 | 16.50 | 12.79 | 12.3 |

The TP4 openings are worked back from the first steady reading after the drafter had loaded (2.8 GiB).

The reserve is 18.5 GiB: 12.6 needed, 5 for the guard and about 1 to spare. TP4 then takes the largest cache with several GiB over. TP3 and smaller shapes keep 262,144 rows, the size every rank had before.

Two earlier settings are superseded:

- 14.5 GiB (`r10b`) let TP3 rank 2 take 1.07 GiB, and its lowest point was 5.54 GiB, half a GiB above the guard.
- 15 GiB (`r10c`, `r10d`) compared `MemAvailable` alone. On TP4 that read 27.3 to 33.7 GiB in the middle of the weight load, with 5.9 GiB held by the loader and more cached by the allocator, so three ranks of four took the smallest cache and one the largest.

## Cold boot

Empty JIT caches (`bin/spark cache clear --apply`) and no saved conversations; time to API ready.

| Build | Shape | Nodes | Ready, s | Kernels compiled | Workers a rank |
|---|---|---|---:|---:|---:|
| candidate-89 (`r9e`) | `tp4-ring` | dgx1-4 | 1,093.5 | | 2 |
| `r10b`: 8 workers, traced by the serving process | `tp3-switched` | sp5-7 | 753 | 676 in 589 s | 4 |
| `r10c`: traced in the pool | `tp3-switched` | sp5-7 | 618 | 676 in 381 to 462 s | 4 to 6 |
| `r10c` | `tp4-switched` | sp1-4 | stopped | see below | 13 |
| `r10d`: templates corrected at import | `tp4-switched` | sp1-4 | 351 | 674 in 201 to 204 s | 13 |

The first TP4 boot of `r10c` was stopped after seven minutes. On ranks 0 and 1 one kernel failed to compile, which sent the other 427 back to threads. Two of TileLang's CUDA templates were corrected in place while the first sparse MLA kernel was traced, and nvcc read one of them before and after the change. They are now corrected when the module is imported, before anything compiles.

### Compile workers

300 kernels of the TP3 set compiled by the pool into an empty cache on sp8, with no engine running. "Fast" is the 8 fast cores that are not the proxy's; "all" adds the 5 efficiency cores.

| Workers | Cores | Seconds | Memory, GiB |
|---:|---|---:|---:|
| 8 | fast | 88 | 6.1 |
| 13 | fast | 93 | 9.0 |
| 13 | all | 71 | 9.9 |

With the serving process still tracing (82 MoE kernels, before the pool traced), more workers did not help, because they waited for it:

| Workers | Cores | Node | Seconds | Memory, GiB |
|---:|---|---|---:|---:|
| 8 | fast | sp5 | 35.7 | 8.0 |
| 8 | fast | sp6 | 37.8 | 7.1 |
| 13 | all | sp5 | 37.1 | 11.4 |
| 13 | all | sp7 | 36.6 | 11.5 |
| 16 | all | sp6 | 38.1 | 14.5 |
| 16 | fast | sp7 | 43.7 | 13.6 |

All 676 kernels of the TP3 set took 209 s with 8 workers, and 673 of the cache keys equal those the serving process made. The other three are the post-update kernels, whose source changed.
