# A prompt buffer that is dropped while the GPU uses it

**Question.** The prompt buffers with a fixed address (`_MappedDeviceArray`) gave their memory back the moment their tensor was dropped. May kernels
still be using it then?

**Answer.** Yes, and the GPU then reports an illegal address, after which the process cannot use it any more. PyTorch's own memory has no such fault,
because its allocator keeps the block. `__del__` now waits for the GPU before it unmaps.

**When it happens.** The engine drops such a buffer in two places (from reading the code): when a LoRA needs a larger one, and at the end of the
process. A scratch workspace that has to grow would be a third, but vLLM refuses that once its size is locked. No such error is known from a real
run; a test found it. The wait costs nothing while the engine serves, because no buffer is dropped then.

One variable: the wait in `_MappedDeviceArray.__del__` of `expert_slots/cache.py`. Base: `8090b70965a`, then candidate-91 r15 (`ae5f6e51511`)
merged in.

## Test

`test_a_buffer_may_be_dropped_while_the_gpu_writes_it` fills a buffer of 32,816 rows twenty times and drops it at once, three times over.

| Commit | Image | Node | Result |
|---|---|---|---|
| `8090b70965a` with the new test | candidate-91 r12 | dgx4 | fails: illegal address |
| `b1d67e59724` | candidate-91 r12 | dgx4 | `test_prompt_memory.py`: 12 passed |
| on r15 | | | to run |

No engine has been started with this change yet.

## Cluster shapes

- **Acts on:** shapes with buffers of this kind, which is one Spark today (`expert_offload.prefill_memory_slots`).
- **Measured on:** unit tests on one Spark, no engine start.
- **To test on two, three and four:** nothing while `prefill_memory_slots` is 0 there. A shape that sets it needs the test above, and one request with
  a LoRA after one without if it serves LoRAs.
