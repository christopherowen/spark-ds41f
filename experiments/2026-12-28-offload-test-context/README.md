# The KV offload tests build the request context of vLLM 0.36

- **Date:** 2026-12-28
- **Status:** cause found and repaired; the repaired tests have not run in the image yet
- **Base commit:** `9f61dd05632` (`exp/2026-12-27-candidate-91`, r14)
- **One variable:** `_TestReqContext` in `tests/test_kv_nvme_offload.py` makes vLLM's own `ReqContext`, and the stub for machines without vLLM has the form of 0.36.0. No code of the package changes

## What was seen

Six tests of `tests/test_kv_nvme_offload.py` and `tests/test_nvme_sparse_kv_levers.py` fail in the image `exp-candidate-91-r12`, with the code of r14 as well as with
`exp/2026-12-28-kv-staging-memory` (dgx2, 22:33 UTC: 6 failed, 13 passed, both times). All six stop on the same line, before they reach our code:

    AttributeError: property 'num_prompt_tokens' of '_TestReqContext' object has no setter

## Cause

vLLM 0.36.0 (`770a0d5eab9`) made `ReqContext` a frozen class with the token counts as fields. The helper derived a class from it in which they were properties, so an object of it could not be made. The stub
for machines without vLLM still had the old form. Since the move to 0.36 (`a96d014a928`, 2026-12-25) these tests have checked nothing past that line in the image. `tests/test_kv_saved_slots.py` uses the same helper.

## A fault of its own beside it: the two-phase load

`_should_use_selective_recall` (`kv_offload/manager.py`) decides whether a returning conversation first loads a small part of each block and the rest later. It needs the number of tokens that are on
the GPU already, and reads it from `_request` or `num_gpu_computed_tokens` of the context. 0.36.0 has neither, so the number is 0. The new field `num_computed_tokens` would not repair it: when vLLM prepares
the load of a waiting request it has not set that count yet. With 0 the text still to come looks longer than it is, and the blocks are loaded whole. That is the safe side, and no profile turns the two-phase load on.

It was turned off on 2026-12-22 (`0873c54f6f2`) because blocks could stay in the GPU's cache without their main part and ranks could disagree about it. It was never measured on a GPU.

What it could save at most, calculated: 184,320 of a block's 227,840 bytes come later. At the 10.4 GB/s at which the native engine loaded 32 blocks on dgx2 (0.7 ms), that is 2 ms for a conversation
of 32,768 tokens, 7 ms for 100,000 and 72 ms for 1,047,000.
