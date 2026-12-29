# The pool of KV values shared by all conversations is removed

Status: all unit tests pass. No engine has run it on its own; nothing served changes.

Base: `e22e926fca2` (`exp/2026-12-29-remove-two-phase-load`), which changes the same files and is merged in candidate-91 r16. One change: code that no served profile uses is gone.

## What it was

For every 256 tokens the engine keeps 43,520 bytes of index keys and 184,320 bytes of values, on layers 2, 8, 14 and 20. `sparse_kv_pool`
([2026-12-20](../2026-12-20-nvme-sparse-kv-recall/README.md)) kept only the index keys in vLLM's blocks. The values went to a pool of their own that all conversations share, with the rest of them in a file on the drive, and a step fetched
the blocks that its attention had picked.

## Why it goes

**It frees almost nothing.** The values of all blocks that a step picks must be in memory together, and they stay until the step ends. With no slot left the pool raises an error. The 32K rows of a prompt chunk can pick almost any block of a full context, so
the pool has to hold one full context's values, and that is what vLLM's blocks hold today.

Calculated for one full context of 1,048,576 tokens with the shared window blocks (`count.py`, with the rules of `scripts/kv_capacity.py`; not measured). A slot is 17 MiB on one Spark; on two, each node keeps half an expert, 8.5 MiB:

| Room for the values | One Spark | Two Sparks, each node |
| --- | ---: | ---: |
| as in the pool's own profile | 15 slots fewer | 82 slots fewer |
| just enough for one full context | 2 slots more | 3 slots more |
| none at all, which cannot run | 44 slots more | 87 slots more |

**It costs more than that.** Its profiles switch saved conversations off. At each of the four layers the CPU waits for the GPU's list of picked blocks, and a missing block is read from the drive while the step waits.

**It is off and was never measured on a GPU.** Only the two profiles of its own experiment name it.

## What changed

| Part | Removed |
| --- | --- |
| `kv_offload/sparse_pool.py` | the whole file, 1,014 lines |
| `kv_offload/worker.py` | `extract_selected_gpu_block_ids`, which only the pool still used |
| `kv_offload/slot_table.py` | the reserved slot 0 and two flags of the pool. The table itself stays: saved conversations use it |
| `model/attention.py`, `model/model.py`, `model/model_state.py` | the question at each layer and step whether the pool is on |
| `cluster_features.py`, `scripts/recipe.py` | the setting `sparse_kv_pool`. A profile that names it is now refused |

Code: 26 lines added, 1,417 removed. Tests: 6 added, 224 removed, all of them tests of the pool.

The blocks of the attention window keep their 128 tokens. Only the pool set another size.

The profiles `tp1-sparse-pool.json` and `tp2-direct-sparse-pool.json` of 2026-12-20 stay as a record. They run only with the code of their time.

## Tests

`run.sh DIRECTORY`, from a clean checkout of the branch, no engine. dgx2, 2026-12-29 01:50 to 01:58 UTC, image r12 with the code of `6c74dac48eb` mounted, beside other containers (`results/`):

| Tests | |
| --- | --- |
| save, load and the scheduler's side (`drive`) | 142 passed |
| attention, adapters and compressor (`model`) | 121 passed |
| the repository's own tests of the drive (`offload`) | 45 passed; the two that are gone tested the pool |
| recipe, with the refusal of the setting, and undefined names, on the host | OK |

## Cluster shapes

- **Acts on:** every shape has the code, and it is off for all of them.
- **Measured on:** no shape. The tests use one GPU.
- **To test on the others:** nothing of its own. Any boot that answers and loads a saved conversation runs the changed files.
