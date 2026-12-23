# Fixes candidate-88 still lacks

**Status: written, not built, not run on a GPU.** Base: `efa7e9a3a45` (candidate-88 r7).

| Commit | Fixes | Evidence so far |
|---|---|---|
| Let a long file edit finish under the runaway guard | A file edit that copies more than about 3,100 tokens in a row was cut off, and its tool call could not be read. | Reproduced and fixed on release 1221 by the contributor: 4 of 4 long edits cut off before, none of 5 after |
| Wait for the early Engram fetch before the MoE output | On four or more nodes, prompts above 5,461 tokens a step: nothing ordered the fetch's last copy against the next write to the same memory. | Found by reading. No wrong answer has been traced to it |
| Hold a site's own build to the release it is based on | `bin/spark doctor` gave 36 wrong warnings over 12 of 15 shapes to a site that builds 1221 itself. | None after, on the same 15 shapes |

The first is from pull request 1478 by Voktolom, with its tests and [record](../2026-12-22-forward-prompt-copy/README.md). The second was pointed out in pull request 1472 by Jordi Posthumus.

## The guard's rule

After 100 full copy-draft steps in a row, the scheduler looks the copied window up in the request's own prompt.

| The window is | Result |
|---|---|
| a forward copy of the prompt, not copied before | goes on, and the count starts again |
| text that repeats itself | stopped, as before |
| a second copy of the same span | stopped, as before |
| not in the prompt | stopped, as before |

Two cases are still cut off that arguably should not be: a file asked for twice in one answer, and long stretches of the prompt copied out of order.

`efdb085e1be`, on `fix/2026-12-23-stability-audit` and `cleanup/2026-12-23-no-default-off`, fixes the same fault another way: it stops a request only when its output repeats itself three times. **Take one of the two; they conflict.** This one is here because it has run on hardware and stops loops sooner. Where each stops, in tokens, on simulated output with every draft accepted:

| Output | r7 | This branch | `efdb085e1be` |
|---|---|---|---|
| 9,000-token file from the prompt | 3,100 | finishes | finishes |
| A 5,000-token file, twice | 3,100 | 6,200 | finishes |
| Two 5,000-token stretches, the later one first | 3,100 | 6,200 | finishes |
| Loop of 1,066 or 700 tokens | 3,100 | 3,100 | 6,200 |
| Loop of 7,000 tokens | 3,100 | 9,300 | 21,700 |

## Passed, on a laptop only

- The whole host test suite: 1,201 tests, 2 skipped.
- `test_runaway_guard.py` with torch and vLLM stubbed: 28 of 29 cases. The other one needs the real vLLM.
- The guard on its own, in the table above.
- The real all-heads prefill function over stand-ins: it waits after its output projection, on a node without rows too, and only when a fetch was started.
- `check.py` against a stand-in server: it passes good answers and fails cut edits, a loop that runs on, and wrong codes.

## Not run

The image build, the package tests against the real torch and vLLM, and every boot. `test_runaway_guard.py` and `test_deepseek_v4_1_attention.py` cover the first two commits.

## To queue

Do none of this on a node while a window or a benchmark is running there, including builds and CPU-only tests.

**In candidate-88's next build:** take the commits, build and test it as usual, and add `check.py` to its gate the way `gate-tp4.json` does. The lock and profiles here are then not needed.

**On its own:** the lock names this branch's package tree. vLLM, SparkNet, TileLang and NCCL are r7's.

```sh
bin/spark --cluster-config experiments/2026-12-23-copy-guard-and-engram-fixes/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-23-copy-guard-and-engram-fixes/tp4.json build check
bin/spark --cluster-config experiments/2026-12-23-copy-guard-and-engram-fixes/tp4.json build image --apply
```

Then the release tests (`docs/release-benchmark.md`), and:

```sh
bin/spark candidate queue tp4-ring experiments/2026-12-23-copy-guard-and-engram-fixes/gate-tp4.json --apply
bin/spark candidate queue tp4-ring experiments/2026-12-23-copy-guard-and-engram-fixes/qualify-tp4.json --apply
```

To see the fault first, run `check.py` against r7 while it serves in a window. The four edits of 4,900 and 11,000 tokens should fail and the rest pass.

## Reading it

| Result | Ship |
|---|---|
| The check passes, greedy output matches r7's, speed is within r7's recorded range | all of it |
| An edit is cut off | not the guard change. Look for `Runaway guard:` in the engine log |
| The loop runs to its limit | not the guard change |
| A code is wrong | nothing until it is explained. Run the check on r7: if it fails there too, it is not from here |
| Prefill is slower on both boots | not the wait. It should cost nothing, since the fetch normally ends long before it |

The doctor change is host code. It needs no build and can ship by itself.

## Left out

- **The tile size on three nodes** (pull request 1472). The third node cuts a long prompt into larger tiles than the other two. Both ways make the same exchanges in the same order, so nothing is wrong with that.
- **The shared-experts term of a paused prefill** (pull request 1472). Nothing in candidate-88 turns that term on.
- **Finishing two-phase NVMe recall** (pull request 1472). candidate-88 restores whole blocks, and no shipped profile asks for two-phase recall. A profile that does still needs this fix.
- **The Engram overwrite of issues 1471 and 1482.** Already in candidate-88, and confirmed on four switched nodes. Nobody has confirmed it on three.
