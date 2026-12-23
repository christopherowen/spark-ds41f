# Conversations on NVMe across a restart, and a GPU test of restoring them

**Status: written, not built, not run on a GPU.** Base: `0bba7108c86` (candidate-88 r8c).

| Part | What it does |
|---|---|
| Saved list | The head keeps a list of the KV blocks on NVMe in `cache/ds41_kv_nvme/kv_slots.bin`. The next start of the same profile goes on from it, so a conversation is restored instead of prefilled again. Until now every start was empty. |
| `cluster start --empty-kv-cache` | Starts without the saved conversations. The lab passes it for every arm, unless the arm sets `keep_kv_cache`. |
| `scripts/kv_restore_gate.py` | Forces conversations out of GPU memory, restores them from NVMe, and compares text, logprobs and time with a cold prefill. It does so before a restart and after one. |

There is no setting for it: it is how the offload works.

## When saved blocks are used

Only when all of these are the same as when they were written: image and its labels, mounts, environment, engine arguments, and the names, sizes and times of the weights, adapter, steering file and any mounted source file. The host works out a digest at each start and gives every rank the same one. Any difference starts empty.

The list is never trusted by itself. Every rank still checks each block's label and checksum when it reads it, and a block that fails is prefilled again.

| Event | Result |
|---|---|
| Clean stop, crash or `kill -9` | Kept. A block being written at that moment is not listed |
| Power cut | The newest blocks may be lost |
| A node lost its ring file, or a block is damaged | That conversation is prefilled again, once |
| The list is damaged, or the disk is full | Starts empty, or goes on without a list. The engine does not stop |
| Another image, model, adapter or setting ran in between | Starts empty. A lab window therefore costs production its saved conversations |
| `kv_offload` with `verify_crc` false or `failure_policy` "fail" | Starts empty each time, as before |

A node whose ring file cannot be opened at all still does not start. That is unchanged.

## Why lab boots start empty

`scripts/agentx.py` sends the same prompts on every boot. With saved conversations a repeat boot would answer them from disk, and its prefill numbers would be wrong. Sonar's suites are not affected: each request has its own salt.

## Passed, on a laptop only

- The host test suite, except two `test_source_locks` tests that fail on the base in the same way.
- Restarts, kills, damage and full disks with the real manager and four real workers over ordinary memory, using the portable engine rather than the native one: `tests/test_kv_saved_slots.py`.
- A longer random run of the same: 305,000 steps and 6,114 restarts, half of them without a shutdown, with I/O errors and damaged files. 61,514 restores were right and none was wrong.
- Thirteen deliberate breakages of the code. The tests catch each one.
- Reading a full list at start: 0.7 s for 64 GiB a node, 1.5 s for the 128 GiB of one and two nodes.
- The gate against a stand-in engine. It passes good restores and names lost blocks, wrong text and wrong logprobs.

## Not run

The image build, the package tests against the real vLLM, the native engine across a restart, and every boot. How long a restore takes on the hardware is unknown; the gate reports it.

## To queue

Do none of this on a node while a window or a benchmark is running there, including builds and CPU-only tests.

**In the next candidate:** merge the branch, build and test as usual, and add the two jobs of `gate-tp4.json` to the candidate's gate. The lock and profiles here are then not needed.

**Host code comes with it.** `keep_kv_cache`, `--empty-kv-cache` and the digest are in `spark_ds41f/` and `scripts/recipe.py`. Started by older host code, the new image starts empty each time, and the gate's second phase fails. An engine that older host code started shows "vLLM command differs" in `doctor --live` until its next start.

**On its own:**

```sh
bin/spark --cluster-config experiments/2026-12-23-kv-restore-across-restarts/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-23-kv-restore-across-restarts/tp4.json build check
bin/spark --cluster-config experiments/2026-12-23-kv-restore-across-restarts/tp4.json build image --apply
bin/spark candidate queue tp4-ring experiments/2026-12-23-kv-restore-across-restarts/gate-tp4.json --apply
```

The gate boots the same profile twice. By hand, in a window:

```sh
bin/spark --cluster-config experiments/2026-12-23-kv-restore-across-restarts/tp4-dev.json cluster start --replace --empty-kv-cache --apply
python3 scripts/kv_restore_gate.py http://HEAD:8000 --phase before --state results/private/kv-restore-state.json
bin/spark --cluster-config experiments/2026-12-23-kv-restore-across-restarts/tp4-dev.json cluster start --replace --apply
python3 scripts/kv_restore_gate.py http://HEAD:8000 --phase after --state results/private/kv-restore-state.json
```

## Reading it

| Result | Meaning |
|---|---|
| Both phases pass | Ship it. Record the times to the first token, cold against restored |
| `cached` fails before the restart | Blocks are not saved or not found. The fault is older than this branch |
| `cached` fails only after the restart | The list was not used. The head's log says why: look for `KV offload:` |
| `text` or `logprobs` fail for `nvme` but not for `gpu` | A restore gives other values than the prefill. Do not ship the offload until it is explained |
| They fail for `gpu` too | Not the NVMe cache |
| Restored is slower than cold at a length | Record it. `min_offload_tokens` (4,096) should then be raised above that length |

## Not covered

- What saving costs decode. That needs an arm with `kv_offload` false.
- How often live traffic uses a restored conversation.
- An engine killed on the hardware. The gate restarts it cleanly.
