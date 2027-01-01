# DirectMesh gathers over the ring in two hops instead of three

- **Date:** 2026-12-31
- **Base:** `f262e81057d` (candidate-92, revision 7), SparkNet `6838c9b796f3` plus 17 patches (tree `1a74aef1ff11`)
- **Branch:** `exp/2026-12-31-two-hop-gather`
- **Status:** SparkNet part measured and checked on the four-Spark ring. No image is built and no model has been served with it.

## Hypothesis

DirectMesh's `ring4` all-gather waited for three hops one after the other. Two are enough: every rank sends its whole part to both
neighbours, and each neighbour passes one half on to the opposite rank from where it landed. The cables carry the same bytes. The
gathers of a prompt should get shorter, and most where a hop costs more than the bytes.

## Intended delta

Two patches in `../2026-12-29-candidate-92/sparknet/`, on top of candidate-91's series. They are the changes of
[christopherowen/dgx-spark-networking#19](https://github.com/christopherowen/dgx-spark-networking/pull/19), fitted to the 17 patches:

- **0018, the schedule.** Below 1 MiB per rank the lanes run freely. From 1 to 4 MiB a hop starts when both rails have arrived, because
  free lanes drift apart there and move about 5% less. Above 4 MiB each rail gets a second connection. Large writes start on a 512-byte
  boundary. The mesh ABI is 3, so ranks with different schedules refuse to connect.
- **0019, failures.** It is not about speed, and separate so that it can be judged by itself. When a rank dies, the others end within 4 s
  and name it. Until now they waited out the timeout.

What differs from the pull request: `chain3` keeps its own schedule and its helper `mesh_flags_ge`. Failures travel over `chain3`'s
two neighbours as well, and a rank tells its neighbours before `mesh_release_waits` lets the GPU go on. The three waits that only this
series has look for a failed neighbour too. The switched path only gains 0019.

`tp4-ring` is the one shape whose schedule changes. All shapes get the new tree, because they share the lock.

## Quality and safety gates

- Every byte arrives as before, in every call of the check. Nothing is summed in an all-gather, so no output may change.
- The all-to-all, reduce-scatter, all-reduce and broadcast stay bit-exact on the GPU.
- No size gets slower by more than its runs differ.

## How to run it

`benchmarks/mesh_ring.c` of the pull request, built against each tree, on all four nodes at once (`NODES` is the site's ring map):

    gcc -O2 -std=gnu11 -Iinclude mesh_ring.c sparknet/oneshot/_roce_proxy.c sparknet/oneshot/_roce_config.c -libverbs -lpthread -o mesh_ring
    SPARKNET_ROCE_HOST_WAKE=0 mesh_ring NODES RANK HEAD PORT time 2 4096 65536 262144 1048576 2137344 4194304 8388608 20725760
    SPARKNET_ROCE_HOST_WAKE=0 mesh_ring NODES RANK HEAD PORT check 100
    SPARKNET_ROCE_HOST_WAKE=0 mesh_ring NODES RANK HEAD PORT die 1 60000

The GPU test is SparkNet's `tests/gpu/test_direct_mesh_4node.py` in the image `spark-ds41f:exp-candidate-92-embedding`, with each tree mounted.

## Results

Median of the slowest rank in µs, host memory, old and new in turn (`runs/c92-*.txt`):

| Bytes per rank | old | new | old | new | old | new | change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 13.8 | 10.9 | 13.0 | 10.6 | 13.3 | 10.1 | -21.2% |
| 65,536 | 22.3 | 16.5 | 21.5 | 16.8 | 21.5 | 16.4 | -23.9% |
| 262,144 | 50.4 | 47.3 | 49.9 | 47.6 | 49.7 | 46.9 | -5.5% |
| 1,048,576 | 142.7 | 144.1 | 141.7 | 143.4 | 142.5 | 144.2 | +1.1% |
| 2,137,344 | 297.0 | 272.5 | 296.5 | 271.2 | 296.7 | 273.2 | -8.2% |
| 4,194,304 | 504.0 | 507.4 | 502.7 | 506.1 | 504.6 | 508.5 | +0.7% |
| 8,388,608 | 1078.1 | 1023.7 | 1075.7 | 1022.9 | 1079.0 | 1022.5 | -5.1% |
| 20,725,760 | 2709.2 | 2433.5 | 2705.8 | 2430.5 | 2710.0 | 2431.7 | -10.2% |

20,725,760 bytes is a full prompt chunk's main gather and 2,137,344 its smaller one. **1 MiB and 4 MiB miss the third gate:** they are 1.4 and
3.7 µs slower in every pair, more than the runs differ. DS4.1 has no gather of these sizes in a full chunk; a shorter last chunk can have one.

On the GPU, two runs each in turn (the logs in `runs/` are of the second):

| Gather | old | new |
| --- | ---: | ---: |
| 20.7 MB per rank, zero-copy | 2.689, 2.655 ms | 2.404, 2.422 ms |
| 21.6 MB per rank, staged | 3.134, 3.170 ms | 2.817, 2.860 ms |
| 2.14 MB per rank, staged | 0.433, 0.385 ms | 0.411, 0.392 ms |

- **Bytes:** 0 wrong on all ranks in 100 random calls. On the GPU the all-gather, all-to-all, reduce-scatter, all-reduce and broadcast are bit-exact.
- **Failures:** with rank 1 killed and a timeout of 60 s, the others end after 3.8 s and name it.
- **Simulator:** all of `tests/oneshot_sim` passes with the address and undefined-behaviour checks. The mesh half, which these patches change, ran on a
  Spark (ARM64) and on an x86-64 host, the one-shot half on the x86-64 host only. The mesh half also passes with 0018 alone.
- **Fails with and without the patches:** the GPU test's last check, that an idle relay wakes at most twice. It counted 525 and 548 without
  them, 515 and 530 with them, and 512 in a first run. The cause was not looked for.

**Changed after these runs.** The review of the pull request found two mistakes, and both patches are corrected (SparkNet tree `e967324542a8`;
the runs above are of `cf3b3aa4d3fb`):

- 0018: a rank that is held up can find its neighbours in the next gather already, with its own flags overwritten. It then waited until the
  timeout. A later gather's flag now counts as "all of this one has landed", as in the old schedule. The worker gives gathers in a row
  flags of their own, so DirectMesh in the engine did not come near this; direct callers of `roce_mesh_allgather_ring` could.
- 0019: when the card itself reported the write that got no answer, the neighbours were told of the surviving rank instead of the dead one.

The simulator has a check for each. Both fail on the pull request's code before the correction and pass after it, and all of the simulator and
`make test-c` pass on the new tree (x86-64). The ring runs were not repeated with it; the corrected lines cost one comparison per look at a flag.

**One stall without an explanation.** The first attempt at the table hung: all four processes of the *unpatched* build were alive after two
minutes with nothing printed, and so were the three runs that were started beside them. A transfer that hangs ends with an error after 10 s, so
it was probably at the start or at the end of the program. It did not come back in 7 runs of the same command (3 unpatched,
4 patched) and 24 short starts, 12 of each build.

## Conclusion

The schedule is faster at the sizes that a prompt uses and in small gathers. What it is worth in a prompt's first token is not measured. By
calculation it is **at most about 0.6%**, which is probably too little to see between two starts:

- **What a chunk can save:** the 20 layers that carry every row each have one main gather and one smaller one. On the GPU the main one got about
  0.26 ms shorter, on the host the smaller one 0.02 ms. That makes 5.6 ms. A full chunk of 16,192 rows takes about 1.0 s at the 16,238 tok/s in
  `manifests/benchmarks/2026-12-21-spark-ds41f-1221-tp4.json`.
- **Why it may be less:** this counts as if the GPU waited for every byte. `gather_many_async` and `gather_mxfp8_async` in
  `model/sp_prefill.py` let other work run during some of the gathers, and a shorter transfer saves nothing there.
- **Why the transport's 20% does not carry over:** two hops save one wait, a few µs per gather, and not one byte on a cable. That is a fifth of a
  64 KiB gather and little of a 20 MB one. The 10% at 20.7 MB come with the second connection per rail and the 512-byte cuts.
- **Decoding:** its small gathers that go over DirectMesh save 3 to 6 µs each. How many a step waits for was not counted.

So the reason to carry it is the shorter transport and patch 0019, not an expected gain in tokens per second. **Before the next change to the
transport,** delay the collective on purpose in the engine and see whether a chunk gets longer. That shows in one start whether anything waits for it.

Before it goes into a build: an image with this tree, the prompt suite against candidate-92's recorded `tp4-ring` runs, and the same answers
as candidate-92 in its smoke test.
