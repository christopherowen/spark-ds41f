# The API server gives its memory back after a very long text

**Status:** measured without an engine; the change is not written yet.

- **Base:** `8705c124767`, rounds four to six for candidate-91.
- **Problem:** after `/tokenize` of 1,046,941 tokens the API server holds 223 MiB more, a prompt of the same text leaves another 127 MiB there, and about 230 MiB of free memory lie on the CPUs' own lists, where `MemAvailable` leaves them out (boot of round four, one Spark, dgx4: `2026-12-29-round-four-boot`).
  One Spark has 2.73 GiB available at the least, the memory guard's limit is 2 GiB, and with a connected screen about 0.4 GiB less is there.
- **First question:** who keeps the 223 MiB? The tokenizer alone keeps about 180 after four texts, of which `malloc_trim` gave back 30 (`2026-12-29-round-four`).
- **Measurement:** `measure.sh OUT.txt` runs vLLM's API server without an engine (`vllm launch render`), sends texts of rising length to `/tokenize` and then tries the ways to give memory back one after the other: Python's collector, `malloc_trim`, PyTorch's allocator, the tokenizer's caches.

## Who keeps it

One run on dgx2, 29 December, 06:57 UTC, image r12, no engine, eight encoding threads (`results/dgx2-before.txt`). Anonymous memory of the server process, MiB:

| | Server | Change |
|---|---:|---:|
| before | 943 | |
| after 982,515 tokens through `/tokenize` | 1,253 | +310 |
| the same text again, and a shifted one | 1,255 | +2 |
| the same text as a chat message | 1,375 | +120 |
| `gc.collect()` | 1,375 | 0 |
| **`malloc_trim(0)`, 6 ms** | **1,079** | **-296** |
| the tokenizer's caches of pieces dropped, then trimmed again | 1,059 | -20 |
| its cache of words emptied, then trimmed again | 1,059 | 0 |

- **Most of it is free memory that the C library keeps:** 244 MiB in the arena of one encoding thread and 65 in the main one.
- The caches are not worth touching: 20 MiB, and the next long text needs them again.
- 116 MiB stay above the start whatever is done. Who holds them is not known.
- **Trimming alone is not always enough.** The first trim raised the node's available memory by 298 MiB. The second, after one more long text, took 154 MiB from the server and the available memory did not move: the CPUs' own lists grew by 136 MiB instead.
  Other programs ran on the node, so single figures of the lists are uncertain.
- One run, and without an engine. The boot of round four had 223 MiB in the server after its long text, here it is 310.

## Cluster shapes

- **Acts on:** the node that runs the API server, on every shape. It matters most on one Spark, where the least is free.
- **Measured on:** one Spark, the problem only.
