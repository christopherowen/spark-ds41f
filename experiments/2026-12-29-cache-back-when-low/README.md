# Give PyTorch's cache back before little memory reaches the guard's limit

**Status: written, unit tests passed; its boot on a node with a screen is to come.** Base: `exp/2026-12-29-rounds-four-to-six` (`2e1a8bea9da`). Branch:
`exp/2026-12-29-cache-back-when-low`; joined with round seven on `exp/2026-12-29-cache-back-with-round-seven`. The one variable: when the engine frees what PyTorch keeps unused.

## The problem

PyTorch keeps every block it once got from the driver. A prompt step of another length fits few of them and gets its own beside them. On one Spark that is up to about 1 GiB. In
the boot of round four (`exp/2026-12-29-round-four-boot`, `dgx4`, no screen) the available memory went down to 2.73 GiB at the start of a long prompt, and 3.95 were free again when
the cache was emptied after it. `dgx1`, with a screen, has about 0.4 GiB less, and a request that counts the tokens of a million-token text takes 0.2 to 0.5. By calculation that
order of requests ends at 1.8 to 2.1 GiB there. The memory guard stops the engine below 2.

## The change

Before a step the expert slots' pool, which already moves memory between slots and prompts, compares the available memory with a limit:

- **The limit** is the guard's own (`host.memguard_gib`, which the recipe now passes to the engine) plus the most that one prompt step has taken from the driver so far. For a step with
  more rows than any before it is twice that need. So neither the next step, nor another process that takes as much while no step runs, meets the guard.
- **Below it** the engine waits until no launched step uses the blocks, frees them, and writes one line to the log. If what it freed waits on the CPUs' lists, which the guard does not
  count, and that decides, it empties those too.
- **When:** only between two steps, and only after a prompt step. Then nothing more happens until the next prompt step, so there is at most one return for each. A step that only
  decodes keeps nothing new, so it never causes one.
- **The expert slots** are not PyTorch's memory. A return neither frees nor splits them (`test_a_return_frees_only_what_nobody_uses`).

No output can change: only addresses differ.

With round seven, prompts from 1,024 tokens get their memory from the last slots and give it back with them. The watch then covers shorter prompts, and prompts with scores.

## Cost

`cost.py` gives PyTorch's real allocator the requests of a recorded prompt step (4,040 rows), scaled to other lengths, without an engine (`results/cost.txt`, `dgx2`):

| What PyTorch keeps after | MiB | Return, ms | The next step of that length takes longer by, ms |
|---|---:|---:|---:|
| 366 tokens | 64 | 0.9 | 2.5 |
| 1,023 tokens | 222 | 1.8 | 7.5 |
| 25 rising lengths below 1,024 | 622 | 4.3 | 8 |
| ten prompts with scores, 330 to 1,010 tokens | 236 | 1.8 | 11.5 |
| 4,050 tokens | 848 | 5 | 26 to 34 |

Steps of 1,024 rows and more empty the cache anyway today, so the last row is not new. The wait for the launched step is not in these numbers; the next step waits for it too. Reading the
available memory takes 6 microseconds, and happens only between a prompt step and the next return. The case with the CPUs' lists would take about 50 ms.

    python3 cost.py step-4040.json.gz        # in the image, with this commit's spark_ds41

## Tests

`tests/kernels/moe/test_expert_pool_prefill_plan.py` and `tests/test_cluster_features.py`: 25 passed (`dgx2`, image `exp-candidate-91-r12`). All host tests: 1,390 passed, 2 skipped.

## Cluster shapes

- **Acts on:** one Spark, where slots lend memory to prompts (`prefill_memory_slots`).
- **Two Sparks:** nothing to do: 40 prompts of rising length left the level unchanged (`exp/2026-12-29-memory-of-many-lengths`).
- **Three and four Sparks:** not measured; the change does not act there.
