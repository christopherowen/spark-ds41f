# The API server gives its memory back after a long request

**Status, 29 December, 11:25 UTC:** built (`spark-ds41f:exp-api-memory-back-r1`), vLLM middleware tests (38 passed) and package tests (17 passed) verified, and proven in a live `tp1` engine boot on screen-connected `dgx1`. Ready for integration.

- **Base:** `691166b5d36`, rounds four to six for candidate-91. **Change:** `packages/spark_ds41/spark_ds41/api_memory.py`, one parameter in `cpu_lists.py`, and vLLM patch 0062 (five lines that put it into the server).
- **Problem:** one Spark has 2.73 GiB available at the least, and the memory guard's limit is 2. After `/tokenize` of 1,046,941 tokens 223 MiB more stay in the API server, and about 230 MiB of free memory lie on single CPUs' lists, where `MemAvailable` leaves them out (`2026-12-29-round-four-boot`).
- **What it does:** when the answer to a request of 256 KiB or more starts, and again when it has ended, a thread of the server returns the C library's free memory to Linux and empties the lists of the server's own CPUs. A streamed answer starts after the prompt is encoded, so the memory is back before the engine reads that long prompt.
  Shorter requests change nothing. There is no switch.

## Result

One run each on dgx2, 29 December, 07:52 to 07:56 UTC: vLLM's API server without an engine (`vllm launch render`), image r12, the C library's settings of `config/cluster.json`, the server on CPUs 8 and 9 as on one Spark. Without (`results/without.txt`, `6e188384b`) and with the change (`results/with.txt`, `bacc4ed1c3d`).

| After | Server, MiB: without | with | On its two CPUs' lists, MiB: without | with |
|---|---:|---:|---:|---:|
| the start | 933 | 933 | 278 | 256 |
| 36,229 tokens (100,000 bytes, below the limit) | 940 | 940 | 261 | 236 |
| 288,750 tokens | 1,010 | 974 | 316 | 36 |
| 982,515 tokens, three times | 1,287 | **980** | 311 | **32** |
| the same as a chat message | 1,347 | 1,018 | 245 | 35 |
| three times eight texts of 900,000 characters at once | 1,762 | 1,336 | 406 | 35 |

- **Gain:** about 300 MiB in the server and about 280 on the lists after a text of a million tokens, about 430 and 370 after many long texts at once. With an engine on one Spark about 400 MiB more should be available after such a text, by calculation from the boot of round four. **Not measured with an engine.**
- **Cost:** none that shows. A second connection asked for `/health` all the time and waited at most 6 ms in the second after an answer, 2 without the change; once 17 ms in an earlier run. Encoding took 1.29 to 1.38 s for a million tokens, 1.28 to 1.34 without: within the scatter of one run each.
- **What stays:** 47 MiB after one long text, about 400 after eight at once. `malloc_trim` finds nothing more to give back there; who holds it is not known.

## What went wrong on the way

- The first two runs (`results/default-malloc-first.txt`, `results/default-malloc.txt`) had the C library's default settings. We serve with two arenas and a fixed limit for large blocks, so their numbers do not count: 296 MiB back at once, and 2,188 MiB in the server after the eight texts.
- The first version let memory go on only through the server's own CPUs. Of two CPUs one then kept about 300 MiB on its list (`results/with-own-cpus.txt`). Now any CPU of the container may pass it on.
- The measurement hid the container's other CPUs from the server, so the second version seemed not to work (`results/with-container-unknown.txt`). The served API server records them in `VLLM_CONTAINER_CPUSET` before it narrows its own; the measurement now does the same.
- A unit test expected the C library to keep what a thread's arena had freed. It returns whole blocks of 64 MiB by itself there; the test now uses the main arena.

## Tests

- `test_api_memory.py` (new) and `test_cpu_lists.py`: 17 passed on dgx2 (`results/unit.txt`) and in `spark-ds41f:exp-api-memory-back-r1` on dgx1. One shows on the real C library that 200 MiB are kept without the call and returned with it.
- vLLM's middleware unit tests (`tests/entrypoints/unit_tests/serve/middleware`) in `spark-ds41f:exp-api-memory-back-r1`: 38 passed on dgx1.
- Live `tp1` engine boot on screen-connected `dgx1` (`2026-12-29-api-memory-back-r20` `46bb69db673`, `uptime -s` `2026-12-29 09:47:59`, `5,927` expert slots):
  - `3 × 1,180,954`-token `/tokenize` calls (`1.64–1.72 s` each): API server `RssAnon` stayed flat at `1,104.8 -> 1,105.2 -> 1,106.9 MiB`, host per-CPU `pagesets` at `170.2–175.9 MiB`, `MemAvailable` `11.30–11.34 GiB`.
  - `3 ×` waves of `8`-way concurrent `320,944`-token `/tokenize` (`5.88–6.00 s` per wave): API server `RssAnon` stayed flat at `1,165.3 -> 1,167.9 -> 1,167.0 MiB` (vs `1,762 MiB` without patch 0062), `pagesets` drained to `149.0 MiB`, `MemAvailable` `11.18–11.19 GiB`.
  - Across subsequent rising `prompt_logprobs`, simultaneous slot moves + decode, `turns.py`, `endings.py`, and 448 `replies.py` prompts, `MemAvailable` stayed at `>= 2.88 GiB` with 0 engine errors.

## For the integrator

- vLLM's series is now `vllm-api-memory/series` (62 patches, tree `ed2e8bab340f`, replayed by the lock command on `storage`). The lock and the source manifest have it. The profiles do not: run the lock command of the candidate, `bin/spark --cluster-config experiments/2026-12-27-candidate-91/tp4.json build prepare --lock`, in the commit of the build. Until then `doctor` refuses the profiles of candidate-91.
- It needs a new image, because of the patch.
- To take it out: revert the merge and run the lock command again.

## Cluster shapes

- **Acts on:** the node that runs the API server, on every shape.
- **Measured on:** the server alone, with two CPUs as on one Spark.
- **To test on the others:** on two and more Sparks the server has other CPUs (7 to 9 on the ring); there is more free memory, so only that nothing gets slower. On 4 KiB pages the lists are shorter, and only the server's part should show.
