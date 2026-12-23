# Remove the pipeline-parallel shapes

**Status: host side done and tested. Engine side written, not built and not run.** Base: `0bba7108c86` (`exp/2026-12-22-candidate-88-performance`, r8c).

`pp2-tp2-ring`, `pp2-tp2-switched`, `pp2-tp3-switched` and `pp2-tp4-switched` are gone. On `spark-ds41f-1209` the three that were measured were slower than one tensor-parallel group on the same Sparks at every decode and prefill speed. [The table is here](../../docs/switchless-topology.md#why-there-are-no-pipeline-stages). `pp2-tp4-switched` never qualified.

**Variable:** the code. No setting, kernel or arithmetic of another shape is meant to change, so speed and output should not move.

## What changed

| Part | Change |
|---|---|
| Recipe and host tools | The four shapes, their node map example, checks, website drawing and guides are removed. A recipe or start command that still asks for stages is refused. |
| `packages/spark_ds41` | Stage branches in the model, drafter, draft control, runner, worker and CPU pinning are removed. `pipeline_parallel_size` above 1 is refused at start: vLLM's own class for this model says it supports stages, so vLLM would not refuse it. |
| vLLM patches | Not changed. See below. |

Kept: past releases, their pp2 benchmarks and their recipes. A site that serves a `pp2-*` shape stays on a checkout of its release, or moves to a `tp` shape.

## The build

The package works with the vLLM series as it is (`vllm-r8`). Everything the patches still contain for stages runs only when there is more than one. So this can go into the next image as it stands, and the vLLM cleanup can follow in the same build or a later one.

```bash
bin/spark --cluster-config experiments/2026-12-22-candidate-88-performance/tp4.json build prepare --lock
bin/spark --cluster-config experiments/2026-12-22-candidate-88-performance/tp4.json build check
```

Then give the image its own tag before `build image --apply`.

## The vLLM patches

The recorded series stay as they are. For the next build, copy the series into a new folder and:

| Patch | Do |
|---|---|
| `0010` send and receive activations over SparkNet | drop |
| `0011` share draft confidences between stages | drop. It also decides from the stage whether adaptive verification is on. Without it that comes from the drafter alone, as it did before `0011`. |
| `0012` balance decode requests between stages | drop |
| `0037` pause a prefill between layers | rebase: `0012`'s counter is in its context |
| `0013` proxy busy mode | rebase: it re-indents the send that `0010` adds |
| `0018` one lease per step | rebase: it renames a variable in the same send |
| Any other | rebase where a dropped line is in its context. Only `git am` on a prepared tree will show them all. |
| `0006` worker | remove `_pp_p2p` and `SparknetOneShotP2P` |
| `0007` runner | restore upstream's `pp_utils.py`, and with it upstream's calls to `self.pp_handler` in `model_runner.py` |
| `0001` settings | remove `VLLM_PP_SPARKNET_P2P` |

With `0012` gone, remove its test from `packages/spark_ds41/tests/v1/core/test_scheduler_ds41_seams.py` (the one that sets `pipeline_parallel_size=2`). `test_pp_utils.py` in `config/release-tests.json` is upstream's own test and stays.

Upstream vLLM's own pipeline support is not ours to remove.

## Checks for the queue

1. Release tests on one GPU. These cover the edited code: `test_deepseek_v41_serving_contract.py`, `test_deepseek_v4_1_engram.py`, `test_deepseek_v4_1_ced_model.py`, `test_deepseek_v4_1_sp_prefill.py`, `test_deepseek_v4_1_layer_segments.py`, `test_deepseek_v4_1_lora.py`, `test_adaptive_verification.py`, `test_prepare_kernels.py`, `test_roce_cpu_affinity.py`, `test_sparknet_roce_health.py`.
2. A boot of `tp4-ring`, then the determinism gate. The output hashes must equal those of the build without this change.
3. No speed run of its own. The next candidate's usual runs cover it.

**Stop** at any output difference: this change should not cause one.

## Merging

- Candidate-88's `pp2-*.json` profiles are deleted here. If another branch edited one, resolve the conflict by deleting it.
- These open experiments still hold `pp2-*` arms that never ran: `2026-12-22-candidate-88-performance/r6-control`, `2026-12-23-bypassed-fast-paths`, `2026-12-23-draft-controls`, `2026-12-23-full-head-prefill-shapes`, `2026-12-23-two-step-sliced-send`. They stay as records and no longer resolve. Do not queue them. In `2026-12-23-bypassed-fast-paths`, section 5 (no PyNCCL on the pipeline shapes) has nothing left to do.

## Checks done here

On a CPU without PyTorch:

- The host suite: 1,272 tests. Four fail, and the same four fail on the base without this change: two in `test_mid_cut` (`dataclass` loading under Python 3.12) and two in `test_source_locks` (labels and digests of candidate-88's screens). The lock tests report no problem that the base does not have.
- The website page was opened and every shape selected in both fabrics, without a script error.
- Every changed Python file parses, and none has a name left undefined.
- CPU pinning gives the same plan before and after in 1,620 combinations of CPU set, cache layout and settings.

**Not done:** the image, every test that needs PyTorch or a GPU, and any boot.
