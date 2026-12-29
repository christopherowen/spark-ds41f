# Handoff, 29 December 2026, 08:35 UTC

Two pieces of work are open: why freshly written expert files read faster, and packed expert files.
Nothing of either runs or waits anywhere, and nothing starts by itself. Background: `README.md` here.
Terms: a *visit* is one layer in one step; *missing* experts are those it must read from the drive.

`P` below is the folder of the prepared files, on every dgx node:
`~/projects/spark-ds41f/cache/ds41_expert_slots/8108c1f477ea07125394e8be834696f6f9b13cfe/tp1-rank0`

## Before anything on a node

Read `~/spark-hold.json` and `~/spark-request.json` on the node itself and on dgx1. A hold of
somebody else or any request means wait, also for reading the drive. At 08:29 UTC candidate-91-r20
held all four nodes, expected until 10:30 UTC, and may restart them.

## 1. Do fresh files stay faster? (first step, a few seconds)

Found at 07:57 UTC on dgx2: a copy of layer 20 written at 07:54 reads 8 to 9% faster than the
prepared files of 19 and 28 December (9.0 / 10.0 / 12.1 against 8.2 / 9.2 / 11.1 GB/s with
17 / 34 / 102 reads at a time). The cause is open. Read the same copy again; this writes only a log:

    ssh dgx2
    P=~/projects/spark-ds41f/cache/ds41_expert_slots/8108c1f477ea07125394e8be834696f6f9b13cfe/tp1-rank0
    cd ~/tmp/packed/repo && git fetch -q origin exp/2026-12-29-fresh-expert-files
    git show FETCH_HEAD:experiments/2026-12-29-fresh-expert-files/drive_copies.py > ~/tmp/packed/drive_copies.py
    cd ~/tmp/packed && uptime -s && python3 -B drive_copies.py read reads.jsonl $P/layer_020.bin $P/layer_005.bin \
      $P/layer_030.bin $P/layer_039.bin a/fresh/layer_020.bin a/packed/layer_020.bin.packed a/again/layer_020.bin.packed \
      ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe/model-00020-of-00048.safetensors

The last file is a part of the checkpoint of 14 December. Compare only files of one call. dgx2 had
been started at 2026-12-27 22:07:46 (its own clock, UTC+1) when the first reading was made.

- **`a/fresh` is as slow as the prepared files:** the gain fades. The likely cause is then the drive's
  fast area for new data. Note how long it lasted and close it. No regular rewriting.
- **`a/fresh` is still 8 to 9% faster:** the way or the place of writing matters. Then do the large
  test. If it holds, the repair is to rewrite the prepared files once and let the preparation write
  them that way: a change with a branch of its own, before any packing.

The large test, `drive_copies.py write $P OUT --keep 150`, copies all 44 prepared files (282 GB) as the
preparation writes them, and layer 20 in three other ways. Then read the first, a middle and the last
copy at once and after 1, 3 and 8 hours. It was tried only with small files on another machine.
The drive may stay slow for a while after so much writing, so it comes after all timed runs on dgx2.

Known: the preparation writes one file at a time, direct, 16 MiB a write, starting 4 KiB into the file.
Extents do not explain it: prepared 26, copy 11, the two packed files 29 and 50.

## 2. Packed files with a choice per visit

Branch `exp/2026-12-29-packed-experts`. A packed file has 7.66% fewer bytes (layer 20); the GPU unpacks it.

**Measured** (layer 20, 4 rows, dgx2, both files equally fresh, ms a visit):

| Missing | 0 | 1 | 2 | 3 | 5 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| plain | 1.719 | 2.338 | 3.048 | 4.427 | 7.236 | 11.631 | 17.106 |
| packed | 1.717 | 2.644 | 3.318 | 4.149 | 6.776 | 10.994 | 16.059 |

**Calculated** from this table and the misses of a recorded one-Spark boot of 28 December, tokens a
second against all plain. The scripts, `visits.py` and `packed_visits.py`, were announced for
`experiments/2026-12-29-know-the-next-step` on `exp/2026-12-29-know-the-next-step`.

| Requests | All packed | Plain with 1 or 2 missing, packed from 3 |
|---|---|---|
| one, prose | -3.0% | +1.2% |
| one, code | -1.2% | +2.3% |
| one, copying | +4.7% | +5.1% |
| four, prose | +0.7% | +3.2% |
| four, code | +3.6% | +4.7% |
| eight, mixed | +5.3% | +5.6% |

So the choice per visit is the form to build. 60% of the gain with eight requests rests on the
assumption that more than 12 missing gain as much as 12. A newer build misses fewer experts and gains
less with one request. No layer stands out: packing only 10, 20 or 30 layers gives roughly in proportion less.

**State of the code** (59be6242362, unfinished):
- Both files are registered. A call that reads at least `PACKED_FROM` (3) experts takes the packed
  one (`packed_form`, `packed_least` in `_reader.c`). Reads for later and a first half stay plain.
- New count `plain_bytes_read`: the reading ahead in prompts would otherwise wait for bytes that a
  packed file does not have.
- **Never compiled and never run**, nor are the changed tests and `arrive.py`.
- The limit for damaged pieces: the CPU part was checked with `check_on_cpu.py`; the GPU part and
  `test_unpack_kernel.py` have never run.

**Next steps, in this order:**

1. Tests, on a free node, in a checkout of the branch (`OUT` is a new folder outside it):

       CPUS=10-19 MEMORY=24g bash experiments/2026-12-29-proven-for-candidate-91/unit.sh OUT "$(git rev-parse HEAD)" \
         tests/test_packed_tiles.py tests/test_native_reader_failures.py \
         tests/kernels/moe/test_unpack_kernel.py tests/kernels/moe/test_zeros_without_a_sign.py

2. The choice against plain and always packed, with the rows of several requests (dgx2). The first
   folder makes the copy of 07:54 the plain file, so that both files are equally old:

       for r in 4 10 15; do m="1 2 3 5 8 12 20"; [ $r = 4 ] || m="$m 30"; ROWS=$r MISSING="$m" TURNS=40 CPUS=10-19 \
         bash experiments/2026-12-29-packed-experts/arrive.sh ~/tmp/packed/a/fresh ~/tmp/packed/a 20; done

   With more rows the change from plain to packed may belong above 3.
3. Two minutes for the unpack kernels on an empty GPU (never run). Today one expert takes 0.25 to
   0.27 ms. A faster form is worth more than the choice only if visits with 1 and 2 missing gain too:

       docker run --rm --name unpack-forms --pull=never --network=none --gpus all --ipc host --cap-add IPC_LOCK \
         --ulimit memlock=-1:-1 --cpuset-cpus=10-19 --memory=16g -v ~/tmp/packed:/w:ro -v "$PWD/experiments/2026-12-29-packed-experts:/e:ro" \
         -e PYTHONDONTWRITEBYTECODE=1 -w /tmp --entrypoint python3 spark-ds41f:exp-candidate-91-r12 /e/unpack_forms.py /w/one.bin

4. Only if 1 and 2 hold: pack all layers (`python3 -m spark_ds41.expert_slots.packed FOLDER`, time not
   measured) and boot one Spark. No engine has run with packed files.

**Space**, calculated from layer 20: a second set takes about 260 GB, about 6 GB a layer. A packed set
alone would save about 22 GB but loses speed with one request. dgx1 had 285 GiB free at 08:03 and
would keep about 43; dgx2, dgx3 and dgx4 had 603, 606 and 560 GiB.

## Proven

- **-0 as +0:** 8 real experts of each of 40 layers and 2 drafter layers, 19 row counts, the same
  output bits plain, without -0, and unpacked by the GPU (4700ae2da0c). Other experts were not run.
- **Copies do not wait behind kernels in a layer:** ready about 0.02 ms after the last piece. Closed.
- **Host tests:** 1,390 passed, 2 skipped at 0103bba8cd9, before the choice per visit.

## Not to be done, and why

- Do not use "+4 to +4.7%" (a replay without the loss at 1 and 2) or "12 to 13%" (half of it was
  the new file).
- Do not keep experts packed in memory: every use would cost 0.25 ms.
- Do not put a full second set on dgx1, and stop everywhere below 40 GiB free (150 for the large test).
- Do not change or delete the prepared files or the checkpoint. `a/plain/layer_020.bin`,
  `a/packed/layer_020.bin` and `a/again/layer_020.bin` are links to them: remove links, never what they name.
- No build, compile or test on the Mac; nodes get a published commit, never copied trees.

## The memory repair is separate

The cache repair of this work (`exp/2026-12-29-cache-back-when-low`, c01a921a569, with its record) is joined
with `slots-leave-room` in `exp/2026-12-29-one-spark-memory`, 0952d68b140, and has a handoff of its own there:
`experiments/2026-12-29-slots-leave-room/HANDOFF.md`. `exp/2026-12-29-room-and-cache-back` (67272056c4c) is
the earlier join. `last-slots-when-low` (b8f6d6d8c36) is parked for the case that both are not enough.

## Files outside Git

| Where | What | May go |
|---|---|---|
| dgx2 `~/tmp/packed/a/fresh`, `a/packed`, `a/again`, `one.bin` | the copies of 07:51 and 07:54, about 20 GB, and one packed expert | after sections 1 and 2 |
| dgx2 `~/tmp/packed/repo`, `t1`, `t2`, `room-1`, `a/cache` | a clone, test results that are recorded, caches | after sections 1 and 2 |
| dgx1 `~/tmp/unpack` | logs; the copy times are in Git | yes |
| dgx1 `~/proven-tests/repo/experiments/2026-12-29-proven-for-candidate-91/unit-weights.sh` | an untracked file of this work in another checkout | yes, only this file |
| storage `~/tmp/bits` (real experts, Python environment for the host tests), `~/tmp/cbwl`, `~/tmp/reader-tests`, `~/tmp/cbwl-tests.txt` | tools and a checkout | when packing is decided |
| dgx3 `~/one-spark-gains`, `~/round-four`; dgx4 the same and `~/line-2`, `~/many-lengths`, `~/prompt-scores`, scripts in `~/tmp` | earlier boots, perhaps used by other work | only after a look at each |
| Mac `/private/tmp/claude-501/s/511164611548/scratchpad/mfe` | drafts; what matters is in Git | yes |

Some files on the nodes belong to root; remove those through a container. Delete nothing on a node
that somebody else holds.
