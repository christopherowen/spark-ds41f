# The API server gives its memory back after a very long text

**Status:** the measurement is written and has not run; no change yet.

- **Base:** `8705c124767`, rounds four to six for candidate-91.
- **Problem:** after `/tokenize` of 1,046,941 tokens the API server holds 223 MiB more, a prompt of the same text leaves another 127 MiB there, and about 230 MiB of free memory lie on the CPUs' own lists, where `MemAvailable` leaves them out (boot of round four, one Spark, dgx4: `2026-12-29-round-four-boot`).
  One Spark has 2.73 GiB available at the least, the memory guard's limit is 2 GiB, and with a connected screen about 0.4 GiB less is there.
- **First question:** who keeps the 223 MiB? The tokenizer alone keeps about 180 after four texts, of which `malloc_trim` gave back 30 (`2026-12-29-round-four`).
- **Measurement:** `measure.sh OUT.txt` runs vLLM's API server without an engine (`vllm launch render`), sends texts of rising length to `/tokenize` and then tries the ways to give memory back one after the other: Python's collector, `malloc_trim`, PyTorch's allocator, the tokenizer's caches.

## Cluster shapes

- **Acts on:** the node that runs the API server, on every shape. It matters most on one Spark, where the least is free.
- **Measured on:** one Spark, the problem only.
