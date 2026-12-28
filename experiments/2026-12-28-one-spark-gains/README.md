# One Spark: the whole set of 2026-12-28 against candidate-91 r13

- **Date:** 2026-12-28
- **Status:** open. The set is faster and gives the same answers, but one of its boots hung for 19 s; that is explained below, and the part that caused it is taken out
- **Base commit:** `c08cf507ade` (candidate-91 r13), shape `tp1` with 64 KiB pages, 5,640 expert slots
- **One variable:** the set `2c5b6873489` (`exp/2026-12-28-one-spark-gains`): its `packages/spark_ds41`, the vLLM patch for the tokenizers and the slots that its freed memory gives

## What is in the set

| Part | Record |
|---|---|
| The first read of a missing expert leaves before its slot is chosen; the experts of rejected drafts keep their place | `2026-12-28-one-spark-decode` |
| 96-row prompt kernels from 2,048 rows where experts live in slots | `2026-12-28-tall-prompt-kernels` |
| Freed memory, given to expert slots | `2026-12-28-memory-for-experts` |

## Method

Both arms run in the image of r12 (`spark-ds41f:exp-candidate-91-r12`) with the arm's `spark_ds41` mounted over the image's; r13 differs from r12 only there.
The readers in C are built from the mounted source at the first use (ABI 12 and 8 without, 13 and 9 with the set); each boot records which ones its processes have loaded.

1. Unit tests of the set: all of `tests/kernels/moe` and `tests/v1/worker`, the readers, the guesses, the Engram rows, the loaders and the renderer pool, that one with the patched tokenizer files.
   A test counts as failed if it fails again alone and passes with r13.
2. Boots in the order without, sizing, with, with, without. The sizing boot has the set and 5,640 slots; `size_slots.py` gives the set as many more slots as leave no less memory available than the
   first boot without had, on short and on long prompts, less 0.1 GiB for the spread, and at least 3.3 GiB while starting.
3. Every boot answers the same 52 requests at temperature 0: 4 to warm up, 16 alone, 16 in groups of four, 6 to the low-latency model, 6 prompts of 400 to 3,500 tokens, 2 of about 30,000 and 2 of about
   120,000. The long texts are the documents of `917ff6c7bd0`, as in `2026-12-28-memory-for-experts`.

## Rule, written before the runs

Everything stops at a test that fails only with the set, at a boot that fails, and at an answer of the normal model that differs from the first boot's.
Then boots with parts left out find the cause, the freed memory first (`f952a8872d0` is the set without it).
A group counts as faster or slower only if both boots with the set are on the same side of both without.
A start that fails once is tried once more and named: the first start of new kernels compiles them beside the loaded model.

## Results: four boots

Tokens a second from the first token on, mean over each group (`compare.py`):

| | without 1 | without 2 | with 1 | with 2 | change |
|---|---:|---:|---:|---:|---:|
| one request, prose | 18.45 | 18.52 | 19.47 | 19.47 | +5.3% |
| one request, code | 22.47 | 22.55 | 24.08 | 24.02 | +6.8% |
| one request, low-latency name | 30.11 | 30.41 | 32.22 | 31.96 | +6.0% |
| four requests, prose | 28.44 | 28.43 | 30.06 | 30.00 | +5.6% |
| four requests, code | 28.54 | 28.70 | 30.80 | 30.49 | +7.1% |
| after prompts of 400 to 3,500 tokens | 18.58 | 18.57 | 19.87 | 20.46 | +8.5% |
| after prompts of about 30,000 | 18.90 | 18.71 | 19.81 | 19.77 | +5.3% |
| after prompts of about 120,000 | 18.42 | 18.11 | 19.34 | 19.66 | +6.8% |
| the first four requests after the start | 19.35 | 19.63 | **15.01** | 20.84 | |
| the same without the very first | 20.82 | 21.00 | 22.31 | 22.36 | +6.8% |

The first token comes 2 to 5% sooner in every group. The set reads 6 to 11% less from the drive after the first token. The 46 answers of the usual name are identical in all four boots; those
of the low-latency name differ between the two boots without the set as well. The lowest MemAvailable while serving is 3.48 and 3.72 GiB without, 4.05 and 3.97 with.
These numbers are for 5,836 slots, 55 of which the token table paid for.

Tests: 4,519 passed, 5 skipped. Two files fail with r13's package in the same way: `test_prefill_memory_decoupling.py` (its path to the repository's root) and three tests of `test_prompt_memory.py`.

## Tries without a result

- 21:03 UTC: a boot with 5,706 slots, stopped after two minutes. `size_slots.py` had taken the launcher's own use of nearly all free memory, before the engine exists, for the lowest point of the start.
  It leaves about 4.5 GiB in every boot, however many slots follow. The tool looks at the time from the engine's first line now.

## Commands

On the node, whose hold names `memory for experts`:

    main=~/projects/spark-ds41f; work=~/one-spark-gains; mkdir -p $work
    git -C $main fetch origin exp/2026-12-28-one-spark-gains-64k exp/2026-12-28-memory-for-experts
    [[ -d $work/repo ]] || git clone --shared --no-checkout $main $work/repo
    git -C $work/repo remote set-url origin "$(git -C $main remote get-url origin)"
    git -C $work/repo checkout --detach COMMIT && cp $work/repo/experiments/2026-12-28-one-spark-gains/node.sh $work/
    setsid -f bash $work/node.sh all > $work/node.txt 2>&1 < /dev/null
