# A start checks which code it runs

Status: written, unit-tested, and used for its first start on two Sparks. Nothing promoted.

- **Base commit:** `ae5f6e51511` (candidate-91 r15).
- **One change:** `cluster start` compares the checkout's `spark_ds41` with the image's, and records the code that runs.

## Why

A start compared the label that the profile names with the label of the image, and neither with the checkout. A checkout with a newer `packages/spark_ds41` and an unchanged profile
therefore started the older image without a word. Three branches of 2026-12-29 removed settings from the package and from `tp1.json`; with r14's image they would have started the old package
**without** the settings, so with the old defaults: neither the old nor the new behaviour, and nothing in the log to show it.

## Rule

| The engine would run | The start |
| --- | --- |
| the image's package, the same as the checkout's | goes on |
| the image's package, and the checkout has another | is refused. It names both trees, the commit the image is from, the files that differ, and the ways out: build the image, mount the package, or deploy that commit |
| the same, but only tests, text or files that the profile mounts differ | goes on, and says so |
| a package that the profile mounts whole | goes on, whatever the image has. The plan names its git tree and commit; a warning if no known commit has it |
| different code on two nodes, or a mount that a node cannot read | is refused |
| a released image (`upstreams.lock.json` or a lock under `releases/`) | goes on, and says that the release's package runs. For an arm under `experiments/` it is a warning |

There is no switch that turns it off. The container's label `spark.code` holds the same record, and `bin/spark bench` copies it into the run's identity.

The exception for released images is needed: `main` moves on after a release, its package is not the one of release 1221, and a refusal would stop the promoted service from being started.

## The patched sources

vLLM, TileLang and SparkNet were already covered. One byte added to the last patch of each series of candidate-91 gives `patch-set fingerprint differs from source manifest`, an error of the local `doctor` that a
start runs. After `build prepare --lock` the profile names the new trees and the old image is refused by its labels. New here: a profile whose label differs from its own lock is refused for every source;
before, that was compared for SparkNet only, and only on shapes that use it.

## Result

All 28 profiles of candidate-91 r15 pass: the image's package `b3aaeac89412` is the checkout's.

The test arms prepared for the night, each package unpacked where its profile mounts it: every one runs the commit it is named after.

| Boots | Arms and commits | |
| --- | --- | --- |
| `2026-12-28-draft-price-boots` | `without` `acfd7e80c68`, `with` `a2da0e417b6`, `held` `4de50690145` | pass |
| `2026-12-29-eviction-boots` | `held` `4de50690145`, `whole` `de4215bc6aa` | pass |
| `2026-12-29-two-spark-window` | `base` `5a3b86bea1e`, `gains` `0b865a29d40`, `all`, `no-pairs`, `no-plan` `a684d21d262` | pass |

The first two found a fault of the first version of the check: these arms put their package over image r12, whose label is older than the lock. It refused them; a package mounted whole now replaces the image's in that comparison too.

Tests: `tests/test_image_code.py`, and all host tests, in a scratch copy on a machine without a GPU.

## First start with it

Two Sparks, 29 December, 03:50 UTC, `base-1` of `2026-12-29-two-spark-window`: the image of candidate-91 r15 with the locked host memory, and the package mounted from a copy on each node. The plan said (home directory shortened)

    code:    spark_ds41 6997a0a2661c mounted from ~/projects/two-spark-window/cache/two-spark-engine, as in commit 66895069beb3

The boot was meant to run the package of `5a3b86bea1e`. That is right: both commits have the package tree `6997a0a2661c`, and the check names the older one. The label `spark.code` was the same on both nodes, and the engine served.

## Cluster shapes

Acts on every shape, before the engine starts; nothing changes in the engine. With mounts, every node names its files over SSH. Used so far on two Sparks, for one start.
