# Can a waiting kernel read a buffer that the kernel before it still writes?

- Base commit: `3110838d417` (candidate-91 r10).
- Question: the decode kernels are launched while the kernel before still runs and wait at their start (`cudaGridDependencySynchronize`). A read marked constant (`__ldg`, or through a `const ... __restrict__` pointer) may be moved in front of that wait. Does that happen to a buffer the kernel before writes?
- One variable: the constant marking of such reads. Arithmetic, tile sizes, schedules and launch order stay as they are.
- Starting point: `2026-12-28-compiler-pragmas` (commit `77e4e1ee75d`), section "`__restrict__` and early launches". It found constant reads in 268 of 1,249 cached kernels that wait and did not check the order of launches.

## Rule, written before any check

**Which kernel can still be running.** A kernel launches its successor only after its own wait (`pdl.chain`), so when kernel N+1 starts, kernel N-1 and everything before it has finished. Only two kinds of kernel can still be writing: the one launched directly before on the same stream, and the last one of another stream that was joined just before. A buffer that neither of them writes is set aside, with its writer named.

**Verdicts**, for each pair of a waiting kernel and a buffer that such a kernel writes:

1. *Reads too early*: in the machine code of any cached configuration, a read of the buffer stands on a path from the kernel's start to its wait. It is fixed, whatever it costs.
2. *Safe by luck*: every read of it stands after the wait, but at least one is marked constant, so another compiler version or tile size may move it. It is fixed if that costs no measurable time.
3. *Safe*: no read of it is marked constant and none stands before the wait.

**The fix** takes the constant marking off that one parameter. Weights and their exception tables keep it.

**Accepted** if the changed kernel writes the same bytes on every compared launch, and in alternating pairs (ten blocks of eight, cold and warm L2) it is not slower with the whole spread below zero. A *safe by luck* kernel that is slower by that measure is reported with its cost and its share of the step, not changed silently.

**Constant reads after the wait.** The wait makes earlier writes visible to ordinary reads. For constant reads the manual gives no such promise. A small probe checks whether one placed after the wait can return old data.

**Changing answers.** This is named as a possible cause only for a kernel of verdict 1, or if the probe returns old data in a pattern our kernels have.
