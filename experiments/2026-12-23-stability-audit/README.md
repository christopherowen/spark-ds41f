# Stability audit fixes

**Status: not built, not run on a cluster.** Base: `efa7e9a3a45` (`exp/2026-12-22-candidate-88-performance`, image r7).

Fixes for the confirmed findings of a stability audit of candidate-88. The fixes in `packages/spark_ds41`, `spark_ds41f` and `scripts` are commits of their own on this branch. This folder holds the ones in SparkNet and vLLM, and the lock that builds all of them.

**One variable:** what happens after something fails. Nothing here should change output or speed while everything works.

## Patches

| Patch | Failure | Before | Now |
|---|---|---|---|
| SparkNet 0010 | A DirectMesh operation fails with others queued behind it | The GPU waits for the queued ones forever | All waits end, and the step raises |
| SparkNet 0011 | Ranks start with different `SPARKNET_ROCE_DIRECT_MESH_MB`, `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES` or `SPARKNET_ROCE_SLICED_ALLGATHER` | They take different paths for the same sum and hang | The start is refused and names the setting |
| vLLM 0050 | A model step produces NaN logits with `VLLM_RAISE_ON_LOGIT_NANS=1` (off in every profile) | It raises only when the sink detector is on | It always raises |

## Checks

These ran on the CPU in the r7 image, on the pinned sources with the series applied.

- SparkNet 0010: the simulator test, with the address and undefined-behavior sanitizers. It queues 16 operations and fails the first. The previous code never releases the others.
- SparkNet 0011: each setting changed on one of four ranks.
- vLLM 0050: an output with NaN counts and no sink events. The previous code does not raise.

## To run

The lock leaves the patch heads empty until the series are replayed. On a build host, from the pushed commit:

```bash
bin/spark --cluster-config experiments/2026-12-23-stability-audit/tp4.json build prepare --lock
```

Then the usual screen of a candidate: a boot and a repeat boot of `tp4.json` against the recorded candidate-88 r7 runs. Output hashes, decode, time to first token and free memory should match.
