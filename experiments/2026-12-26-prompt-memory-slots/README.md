# Slots in the memory that long prompts leave

Base commit: `2400d0aefc6` (`exp/2026-12-26-drafter-waits`), profile
`experiments/2026-12-26-expert-read-options/tp1.json`.

A 16K prompt chunk needs about 2.5 GiB for its hidden states and other buffers. PyTorch keeps that
memory reserved afterwards, so on one Spark it holds nothing while the engine decodes. Measured on
sp5 (`exp/2026-12-26-prompt-memory`, a log line per prompt step):

| | reserved by PyTorch | available |
| --- | ---: | ---: |
| before the first long prompt | 14.81 GiB | 7.12 GiB |
| after a prompt of 116,869 tokens | 18.23 GiB | 3.68 GiB |

`expert_offload.prefill_memory_slots` gives the last slots of the pool memory of their own mapping.
Before a step of 1,024 tokens or more, the experts there that are worth keeping move to other slots
and the memory is freed. Four small steps after the prompt, PyTorch's cache is emptied and the slots
get memory again, if 3 GiB stay available. Releasing 3 GiB takes 38 ms and mapping it 118 ms (sp5).

One variable: `global_slots` 5,320 to 5,520, of which 200 are such slots.
