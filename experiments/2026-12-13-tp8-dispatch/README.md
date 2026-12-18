# TP8 switched all-reduce dispatch

Can a lower one-shot limit improve 32-stream decode without slowing single
requests or cold prefill? The [candidate](candidate.json) inherits
`tp8-switched` and changes one environment variable on all eight ranks.
Use the [1209 release](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1209)
at `dd8841721b1d2f1eab130fed662d130ac3878d9c` as the baseline.
The promoted configuration stays unchanged.

## Why 160 KiB

One row of 5,120 BF16 values occupies 10,240 bytes. The released limit of
1,048,576 bytes admits 102 complete rows. At 163,840 bytes it admits 16.
For eligible inputs of this width, physical rows 17–102 take the existing
[rank-ordered reduce-scatter and all-gather](../../packages/spark_ds41/spark_ds41/tilelang/collectives.py#L714)
instead. A request can occupy several rows during speculative verification.
The registered capacity and the separate exchange and all-gather limits
stay fixed.

The aim is to trade an extra collective launch for less traffic. Small batches
near the crossover may lose. Look for higher C32 output tok/s beyond both
boot repeats, unchanged determinism and no repeatable regression elsewhere.
Reject an arm with request errors, a failed correctness check or a memory
guard trip. A short screen can justify a longer test. Promotion needs the
[release checks](../../docs/release-benchmark.md).

## Repeat the screen

Compare in A–B–B–A order, A for 1 MiB and B for 160 KiB. The released
[suite](../../manifests/suites/2026-12-09-spark-ds41f-1209-tp8-switched)
has no matching seeded C32 bursts. Keep this local comparison separate
from the release record. Keep the image, weights, cache sizing, compiler
settings, vision support and Sonar pin identical on all ranks and boots.

On an idle TP8 site, validate each profile before a coordinated
[start](../../docs/setup.md#7-first-start). Use the same site overrides
throughout. Start a fresh engine for each boot and check image input before
measuring. Never mix settings within a boot. Restore the control after testing.

```sh
bin/spark --shape tp8-switched doctor
bin/spark --cluster-config experiments/2026-12-13-tp8-dispatch/candidate.json doctor
```

The second check warns about the intentional threshold change. On the head,
use the [pinned Sonar checkout](../../config/sonar.json) with Python 3.12.3.
Run the following once per boot with a fresh output directory. The
example uses the default local port. Adjust it to the listener in use.

```bash
python3 -BEuS experiments/2026-12-13-tp8-dispatch/screen.py http://127.0.0.1:8000 control-1
```

The [screen](screen.py) runs both wide determinism modes with a 192-token
limit for short prompts and 64 for the 700-line prompt. In each of three
rounds it sends a code request, a prose request and then 32 concurrent
requests. Each burst response is fixed at 128 tokens. The code seeds are 6, 11 and
23, prose seeds 0, 3 and 33, and burst seeds 702–704. It finishes with two
cold documents each at nominal 16K and 32K. Sonar salts each timed request.
Use the same source corpus across boots and check the resulting input counts.

The pinned Sonar CLI writes each burst receipt and then tries to read a
scalar server metric as a dictionary in `command_run`. The driver catches
only that post-write `AttributeError` and validates the file independently.
The driver checks prompt order, 128 output tokens per request, overlap in each
C32 wave, zero errors, rejections and foreign requests, and matching server
completion counts. It checks for zero preemptions and prefix hits during
bursts and prefill. The determinism suite intentionally reuses prompts.

Use a different output directory for each boot. Before comparing speed,
compare the reference and long-prompt hashes across boots within each
determinism mode. The timed bursts do not check output identity.

## Reporting

Keep the native files and the counter deltas for each boot. Report every
comparison, including adverse changes in first-token delay and prefill.
Average the three bursts per boot, then average the percentage changes
across all four control/candidate pairings. Report each arm's repeat
separately. Include the complete results in the upstream review following
the [contribution guidelines](../../AGENTS.md#hold-benchmarks-of-unreleased-work).
