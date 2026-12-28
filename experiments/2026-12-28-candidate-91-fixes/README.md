# Fixes for candidate-91 r14, each on a branch of its own

Base: `9f61dd05632` (candidate-91 r14). `exp/2026-12-28-candidate-91-fixes` merges all of them, for one test run.
Each branch also merges into r14 alone.

| Branch | Commit | Fault in r14 |
|---|---|---|
| `exp/2026-12-28-fix-memory-count` | `b43785f1423` | With 64 KiB pages Linux keeps freed memory on a list of each CPU and leaves it out of `MemAvailable`. If the thread changes CPU while slots and prompts exchange memory, the slots can be refused theirs. The count includes the list now, and the thread stays on one CPU during a move. |
| `exp/2026-12-28-fix-tall-expert-kernels` | `c9fdc342ef1` | Since 2026-12-20 one and two Sparks no longer use the 96-row expert kernels for long prompts. They start at 2,048 rows again. |
| `exp/2026-12-28-early-constant-reads` | `6c86d696c80` | Kernels mark buffers `__restrict__` that the kernel before them writes, which allows the compiler to read them ahead of the wait. No kernel does so today; the marks are gone and a test looks for early reads. |
| `exp/2026-12-28-drive-save-imports` | `0a7af165438` | The Python drive engine imports modules on the thread of a transfer, which can stretch a save to minutes. |
| `exp/2026-12-28-offload-test-context` | `8187fc640e3` | Six tests of saved conversations stop before they check anything, because their stand-in for a request does not fit vLLM 0.36.0 (since 2026-12-25). Tests only. |

Two more follow as branches of their own and are not in this merge yet: the price of a draft
(`exp/2026-12-28-fix-draft-price`), and kernels that read host memory CUDA did not allocate
(`exp/2026-12-28-fix-gpu-host-reads`).

The commits on `fix-memory-count` and `fix-tall-expert-kernels` are copies (`git cherry-pick -x`) of commits that already
exist on other branches; those branches are unchanged.

## Tests

`./tests.sh OUTDIR HOLDER` on one node without an engine. Results: to be added.
