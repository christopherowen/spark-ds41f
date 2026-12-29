# The row of a start token is not computed again

Status: unit tests pass; no engine has run it yet.

Base: `ae5f6e51511` (`exp/2026-12-27-candidate-91`, r15). One change: `74562f30d7f`.

## The fault

An answer can hold a row that collapsed onto the start of a text: it predicts what the start token (BOS, id 0) predicts. The engine finds such a row by its likeness to the BOS and computes it again without the 16 experts behind the collapse ([2026-12-27](../2026-12-27-bos-expert-block/README.md)). Only decoded rows go through again, never those of a prompt.

The row of a BOS that the model wrote itself is also like the BOS, because it is one. It was taken for a collapsed row too. So the same token had one row when it was decoded and another when it was part of the next prompt, and only the second is what DeepSeek's arithmetic gives. The record of the redo says that BOS rows route as before; for decoded ones that was not so.

## How it was found

The next turn of a conversation should not depend on where in the cached rows it starts ([2026-12-29](../2026-12-29-prompt-against-decode/README.md)). In one conversation it did. `endings.py` of that record ended its first answer after different numbers of words and then always asked the same next turn. dgx4, candidate-91 with the repair of that record, one boot, 2026-12-29 01:12 to 01:17 UTC ([all lines](results/endings-dgx4.txt)):

| The first answer ended after | Cached | The BOS at position 286 | First word of the next turn |
| --- | --- | --- | --- |
| 31, 32, 33, 34 words | 256 to 258 | computed as part of the prompt | F, the same to the bit in all |
| 62, 63 words | 286 | computed as part of the prompt | F |
| 64, 65, 66 words | 288 to 290 | decoded, and done again | A, the same to the bit in all |
| 92 to 98 words | 316 to 322 | decoded, and done again | A |

A and F are 0.040 apart (half the summed difference of the 20 likeliest words' probabilities). The end after 30 words leaves more than 128 rows to compute, so it differs for another reason. The first turn itself was the same to the bit each time. The lines marked `given` sent the first turn's words as a prompt; they differ in every conversation, because a fresh prompt computes only its last 128 rows in layers 20 to 39, so they say nothing about this fault.

In the logs of the two boots before it, each rejected row that could be matched with its request was the row of a BOS, none a collapse.

## When it matters

The model writes a BOS only after its end token, as far as seen here, so an answer that stops at its end has none. The fault touches requests with `ignore_eos`, that is, benchmarks: their text after a BOS changes, and each such row cost one more step.

## The fix

The kernel that compares a row with the BOS also reads the row's own token and does not flag a BOS. It looks at the token only for rows above the threshold, so ordinary steps do no more work. Collapsed rows go through again as before, and every other row stays the same to the bit.

## Tests

- `test_the_row_of_a_bos_is_not_sunk`: two BOS rows and three rows with other tokens, all equally like the BOS, in one step of two requests: only the three are flagged.
- The existing tests of the detector, of the redo and of the kernels that are made ready at the start.

dgx4, 2026-12-29 01:23 UTC, `74562f30d7f` in image r12: `test_gpu_sink.py`, `test_gpu_shard_grammar.py`, `test_prepare_kernels.py` and `test_gpu_sampler_extensions.py`, 165 passed, 3 skipped (cases that do not exist: a dead row without drafts) ([output](results/unit-tests-dgx4.txt)). The new test cannot run on the base, whose detector does not take the rows' tokens.

**Still to run:** an engine with this change. `endings.py URL TURNS.json OUT.json` must give one letter for every end that leaves at most 128 rows, in the conversation with the BOS too, and the log must name no rejected row whose token is a BOS. The redo's own checks (`replies.py` and `right.py` in its record) must find as many good answers as before.

## Cluster shapes

- **Acts on:** every shape. Each profile of candidate-91 uses the detector, and it does not depend on the number of nodes. All ranks read the same tokens, so they flag the same rows.
- **Measured on:** one Spark shows the fault; the fix has run in unit tests on one GPU.
- **To test on two, three and four Sparks:** `endings.py` as above, and `replies.py` of the redo's record, once each.
