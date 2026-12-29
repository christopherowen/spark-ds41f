# The two-phase load of saved conversations is removed

Status: all unit tests pass, alone and merged with the window blocks. No engine has run it on its own.

Base: `558a09558ce` (`exp/2026-12-27-candidate-91`, r15). One change: code that no served profile uses is gone. What is served stays the same.

## What it was

A conversation that comes back from the drive is read in one piece: 227,840 bytes for 256 tokens. The two-phase load ([2026-12-20](../2026-12-20-nvme-sparse-kv-recall/README.md)) was to read only the index part first (43,520 bytes), then the blocks that the attention picks, and the rest between the steps. It kept a second file on the drive for the index parts, so every saved block was written twice when it was on.

## Why it goes

- **It is off, and was never measured on a GPU.** It was on by default from 2026-12-20 to 2026-12-22 (`0873c54f6f2`) on the development branch, and no run with it is recorded. Since then only the profile of its own experiment names it.
- **It had known faults**, listed beside its default: a request that ends early left blocks without their values in the prefix cache, a failed read was not known to the other nodes, and each node left the slower path at its own time. The first two can change an answer.
- **It has almost nothing to win.** It saves at most the reading of the values, 720 bytes a token. At the 10.4 GB/s at which the engine loaded 32 blocks on dgx2:

| Saved tokens | At most saved (calculated) |
| ---: | ---: |
| 8,192 | 0.6 ms |
| 32,768 | 2.3 ms |
| 100,000 | 6.9 ms |
| 1,047,000 | 72 ms |

  The first token of a returning conversation takes 450 to 1,100 ms there. The blocks that the attention picks would have to be read before the first token in any case, so the real gain is smaller still.
- **With vLLM 0.36.0 it would start only for a conversation of which nothing is on the GPU any more.** Otherwise it needs a count that the request no longer carries ([2026-12-28](../2026-12-28-offload-test-context/README.md)).

## What changed

| Part | Removed |
| --- | --- |
| `kv_offload/spec.py`, `scripts/recipe.py` | the four `selective_recall*` settings and the second file. A profile that names them is now refused |
| `kv_offload/manager.py` | the plan, and the slots it held on the drive between steps |
| `kv_offload/worker.py` | the second engine, the jobs made of two parts, reading on demand and between steps |
| `kv_offload/_kv_uring.c` | copying a part of a block: a block is always copied whole |
| `model/attention.py`, `model/model.py`, `model/model_state.py`, `runner/mixin.py` | the question at each layer and step whether such a load is open |

Code: 71 lines added, 1,407 removed. Tests: 3 added, 420 removed, all of them tests of this load.

The shared pool of values for all conversations (`kv_offload/sparse_pool.py`), from the same experiment and also off by default, is a feature of its own and is untouched. It still uses `extract_selected_gpu_block_ids` in `worker.py`.

The files on the drive keep their format: a file written before this change is read after it, and the other way round.

The profile `experiments/2026-12-20-nvme-sparse-kv-recall/tp4-selective-recall.json` stays as a record. It runs only with the code of its time.

## Tests

`run.sh DIRECTORY` on a node without another container, about 2 minutes. It fits no timing: nothing that runs in a served profile was sped up or slowed down.

dgx4, 2026-12-29 01:17 to 01:20 UTC, image r12 with the checkout's code mounted ([alone](results/alone.txt), [merged](results/merged.txt)):

| Tests | Alone, `08dfefa32cc` | Merged with the window blocks, `93724436503` |
| --- | --- | --- |
| save, load and the scheduler's side (`drive`) | 142 passed | 217 passed |
| attention and adapters (`model`) | 112 passed | 112 passed |
| the repository's own tests of the drive (`offload`) | 47 passed | 47 passed |
| recipe and undefined names, on the host | OK | OK |

A first pass the same night failed 3 of the repository's tests, alone and merged. That was the script: it ran them in a container without a GPU and with the image's code. Two of them need git and the SparkNet source, which the image lacks, and one needs TileLang, which is not loaded without a GPU. The script now runs the first two on the host and the third with a GPU.

## For the merge

- The branch with the ends of conversations on the drive (`exp/2026-12-28-shared-kv-blocks-no-memory`) changes the same files. `_g0_base_ptr` and `_g0_stride` in `worker.py` have no user on this branch and stay for that one: its transfers of whole blocks use them.
- `exp/2026-12-29-two-phase-load-window-blocks` (`93724436503`) is that merge, with the conflicts resolved.

## Cluster shapes

- **Acts on:** every shape that saves conversations on the drive. The code was the same for all of them and off for all of them.
- **Measured on:** no shape, see above. The tests use one GPU.
- **To test on the others:** nothing of its own. The save and the load of whole blocks are what every shape already runs; a boot that loads one saved conversation after a restart covers them.
