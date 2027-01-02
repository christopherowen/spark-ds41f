# Candidate 92

This integration starts at [candidate-91 r20](../2026-12-27-candidate-91/README.md)
(`a4c9f246de43a0d8bdbb6a6380bab03613e13c9a`, image
`sha256:c2905f27121e21c48cd42809761013b50584451869d281daade74fa4af7d0d77`).
It tests the interaction of the 17 reviewed changes below. The base, original
profiles, and promoted recipe remain unchanged. The [selection](receipts/selection.json)
records the exact heads. No performance result from a component qualifies this build.

## First attention entry

All shapes use the standard projection from revision 7. The
[embedding table experiment](../2026-12-31-embedding-mix/README.md#decision)
improved the precision of the first coefficients. The end-to-end checks
did not establish a consistent gain in log probability accuracy or speed.
The candidate retains image and adapter support with one implementation.

## Revision 11

vLLM's Rust API server (`vllm-rs`) takes the requests on every shape, in place of the Python one
([record](../2027-01-01-rust-api-server/README.md)). It is built from the same patched vLLM tree
(`docker/Dockerfile`, stage `vllm-rs-builder`). Nineteen patches bring it our names, prompt rules,
tool handling and counters, and replace the Python process that started it by one of less than 20 MiB.
`VLLM_USE_RUST_FRONTEND` is set in every profile. `VLLM_MAX_IMAGE_PIXELS` is gone: the Rust server
refuses it and bounds the memory of images itself.

Against the Python server decode speed is the same, first tokens come as soon or sooner, and the head
keeps 0.7 to 0.9 GiB more. Runs of revisions 9, 10 and 11 back to back showed no difference for one
request on two Sparks. Options that are lost are listed in the record; the patches that only change
the Python server stay in the series but no longer run.

**More experts in memory.** Two Sparks hold 11,650 slots of half an expert instead of 10,900. The last
400 lend their 3.3 GiB to long prompts and to images, as 563 slots on one Spark have done before
([record](../2027-01-01-two-spark-lending/README.md)). One Spark holds 6,003 experts instead of 5,903.

Faults that came up with it, all fixed:

- Two Sparks: PyTorch kept the blocks of every prompt length until the memory guard stopped the
  engine. They now go back before that ([record](../2027-01-01-two-spark-prompt-cache/README.md)).
- One Spark: when memory was short, every second prompt of 1,024 to 4,095 tokens emptied all 563
  slots that can be lent instead of about 55, and took 0.8 s longer
  ([record](../2027-01-01-one-spark-prompt-loans/README.md)).
- Groups of eight at an idle engine came 8 s late on one Spark, 3 to 5 of 18. The Rust server closed
  a group after 1 ms without a request, and requests of one client come up to 3.1 ms apart. It now waits
  as long as a split would cost (0081), and the engine waits for as many as the server announces (0080).
  The smaller groups of revision 10b wait in the Rust server as well. 0 of 18 groups were late on
  one Spark and 0 of 18 on two (image r11e).
- After other work one Spark still split 6 of 72 such groups, and the cause was older than the Rust
  server. The opening that every chat shares fell out of memory although it was used all the time, and
  the step began without the requests that read it back from the drive. It now stays in memory, prompts
  that wait for one end share one read, and an idle engine starts the reads of a whole group before it
  admits any of it: 0 of 72 ([record](../2027-01-02-shared-opening/README.md)).
- Every start on one and two Sparks since 2026-12-28: the swap of GPU programs to a file took pages that hold other data as
  well, and could damage the engine's memory. One start ended with an error. Only programs with pages of
  their own are swapped now ([record](../2027-01-01-program-copies/README.md)).
- An answer to a prompt of 4,000 tokens or more stood still for 0.14 to 0.2 s at its fourth token, when
  the slots took the lent memory back at once. They now get it in parts of 256 MiB beside the steps that
  follow ([record](../2027-01-01-idle-memory-return/README.md)).

The [image](receipts/image-r11l.json) is r11l, built from `e44da5cdc9e`. It has three corrections more than [r11h](receipts/image-r11h.json),
which was in the candidate until 2027-01-02:

- One Spark: a short prompt right after long ones got its first token 30 to 40 ms late, because the lent memory came back in 37
  steps instead of a few ([record](../2027-01-02-late-first-token/README.md)).
- Prompts that wait are ordered by what is left to compute, not by their length. Follow-ups of a conversation no longer wait
  behind new prompts. One Spark, one request a second: the mean first token comes 20% sooner. 24 at once: 32% sooner on one Spark and 26% on two.
  **New prompts wait longer in such a burst,** 13% on one Spark and 26% on two, and the whole burst takes 3 and 6% longer
  ([record](../2027-01-02-cached-first/README.md)).
- Small buffers that last kept 190 MiB unused around them. They have memory of their own now ([record](../2027-01-02-allocator-gap/README.md)).

**What is checked, on 2027-01-02,** with this image unless another is named. "Full load" is a context of a million
tokens, long and short prompts after it, and images:

| Sparks | Starts | What ran | Least memory available, GiB | Late groups of eight |
|---|---:|---|---:|---:|
| one | 5 | answers, speed, groups, prompts of mixed length, full load | 2.77 | 0 of 54 |
| two, 11,650 slots | 5 | the same, full load in two of them | 2.63, 2.77 | 0 of 36 |
| three | 1 | answers, speed, prompts of mixed length | 9.21 | |
| four | 1 | the same, and prompts that wait | 11.02 | |

The least memory is lower than with r11j under the same load (3.05 on one Spark, 2.90 on two), but what is free is the same: more of it waited on the
CPUs' own lists at that moment, which the number leaves out. With them it is 3.21 GiB against 3.17 on one Spark, and 3.12 and 3.10 against 3.12 on two
([memory](../../docs/memory-management.md)). The guard, which stops the engine at 2 GiB, does not count them either.

- Answers: 85 requests, greedy or seeded, are word for word the same in every start on a shape, and the same as
  with the earlier builds of the Rust server. 65 prompts of mixed length too, compared on one and on two Sparks.
- Package tests in the image: 1,042 passed, 1 skipped.
- Repository tests, run with r11h: `test_lab`, `test_deep_prompt_pacing` and `test_prefill_segment_starvation` fail, as
  before this revision.

## Revision 10b

The [short request experiment](../2027-01-01-short-admission/README.md)
uses the size of the previous idle API group to recognize a possible
partial refill. A smaller group can collect peers for up to 2 ms from
the first submission. The extension ends as soon as the group reaches
the previous size. A change from several clients to one can therefore
delay the first lone request. A steady single client, an equal or larger
group, and active traffic keep their original timing. The 2,048 saved
ends and EngineCore admission logic are unchanged.

The [installed image](receipts/image-r10b.json) passed
[two four-node starts](../2027-01-01-short-admission/README.md#installed-results-and-decision)
with matching scores and histories. Returning chats averaged 384.6 ms
to first token against 385.0 ms on revision 10. The extra short check
kept 255 of 256 loops together. The isolated 24-client fill lost 5.3%
on average and the same fill after the full workload lost 0.5%.
Recheck those loads and transitions to a single client during
qualification. Other shapes remain unqualified by this comparison.

## Revision 10

The [saved-end experiment](../2027-01-01-short-repeats/README.md)
retains up to 2,048 prompt and answer ends. It indexes identical tails
and ends by owner. For short prompts a sorted token index bounds the
longest possible prefix. The usual page, image, replay and tie checks
still apply. When a turn reopens an answer, the alignment allowance
can no longer hide a changed question. There is one limit on every shape.

The [installed image](receipts/image-r10.json) passed two warm starts
on the four-node ring. Both matched the scored checks and aged replies
from the repaired 2,048 runs. The [installed comparison](../2027-01-01-short-repeats/installed.md#decision)
measured 385 ms to first token on returning chats against 533 ms on
the repaired 256 scan. Four-board energy fell 12.4% on the full workload.
Short repeats varied with arrival grouping. The [original sweep](../2027-01-01-short-repeats/sweep.md)
isolates capacity before indexing. The installed comparison also
includes revision 9's gather changes. The remaining shapes still need
qualification before a freeze.

## Revision 9

The image `spark-ds41f:exp-candidate-92-r9` was present on all four
ring nodes as `sha256:2f1a3fe6425565374bdadfc5cd35c3ced4573ab4ba1d258ea8ee99e2055f8e69`
when the next revision was prepared.

This revision adds the [two-hop ring gather](../2026-12-31-two-hop-gather/README.md)
to revision 8: two SparkNet patches, nothing else. Patch 0018 shortens the
all-gather of `tp4-ring`. Patch 0019 ends DirectMesh on every rank within
about 4 s of a rank's failure, where the others used to wait out the timeout.
All shapes share the new SparkNet tree, but only `tp4-ring` has a new schedule.

On the ring, without the model, a prompt chunk's main gather takes 10% less
time and a 64 KiB gather 24% less. In the engine this can save at most about
0.6% of a prompt chunk, by calculation. It is not expected to show in tokens
per second or in energy per token. Neither has been measured.

The component measurements alone do not qualify the installed engine.

## Revision 8

This revision brings [the drive-slot fix](../2026-12-31-poisoned-block-slots/README.md),
[question-tail reuse](../2026-12-31-another-question/README.md) and
[shared startup compilation](../2026-12-31-compile-once/README.md) into revision 7.
A faulted KV group stops taking drive slots at its first unusable key. Other
groups can still advance. A whole-block question hit must agree on where
decoder history begins unless a saved end identifies a continued turn.

Every rank with a startup exchange participates. The opt-out variable has
been removed. A rank verifies the actual cache key before using a compiled
entry. The two early four-call batches use the current process. The
[TP4 startup measurements](../2026-12-31-prose-offload-92/startup.md)
use separate test revisions, empty JIT directories and existing weight packs.

Reject short expert reads before publication, drain cancelled reads before
moving slots and keep completed draft reads out of an active replay. A
shorter prompt now gives up excess buffer rows even when it needs another
loan from the expert pool. The [TP1 experiments](../2026-12-31-prose-offload-92/README.md)
keep the same slot counts, copy ceiling, guards and draft policy. They
exclude the direct tile, issuer thread, route write and attention trials.

The [installed check](receipts/verification-r8.md) records both builds.
The selected image is [revision 8b](receipts/image-r8b.json).
The second build changes two test fixtures. Its runtime source matches the
tested TP1 implementation. See the [answer digests](receipts/tp1-smoke-r8.json)
for the single-node check.

## Revision 7

An [optional short-request profile](../2026-12-30-tp1-short-requests/README.md)
disables output weight and compressor prefetch at five and six rows on
64 KiB TP1. It improved the 22-request screen slightly. The 79-request
check showed no clear gain, so the existing shape profiles are unchanged.

[Packaged verification](receipts/verification-r7.md) on dgx4 at
`9f75204c22f707a0e2df1b33eb28807c8a42dbde`. The [installed image](receipts/image-r7.json)
passed 668 focused tests. One test requires two CUDA devices.
The two hardware-only host checks passed in the image. All
[14 answers](receipts/tp1-smoke-r7.json) matched the reference
and revision 6. These checks cover one Spark.

Only large unplanned prefill continuations with resident experts and a
following whole layer get the existing eight-expert split threshold.
The next layer can use slots held earlier in the current layer. The
read-ahead cap stays at 128. Neither copy length, draft pricing,
admission nor the promoted recipe changes.

The [revision 6 package](receipts/verification-r6.md) is the base. The
measured scheduling change is the two-file difference between
`54d9be322ead817c131e79b66d02381e80e1c393` and
`df90ecfdd6a73e1c4623851a26c1d73baeb3b9cd` in `packages/spark_ds41`.
The measurement records are in `experiments/2026-12-30-solo-92/`
on `exp/2026-12-30-solo-92-records`. The trials include
the short-prompt controls, failed higher read-ahead budget, isolated
continuation probe and following requests. The record at
`be648437ac3` includes the second machine. On dgx1 and dgx4
each timed launch completed a 640-expert fill before each long
document. The second 120K prompt reached first text 0.51–0.78 s
sooner across the four comparisons. The first prompt moved in both
directions. Across the two documents the mean saving per pair was
0.71 s on dgx1 and 0.60 s on dgx4. The 22-request control on dgx2
moved by +0.014% ±0.512 percentage points. Carry the change for
long-prompt latency. The full workload has no established additional
rate gain from this change.

## Revision 6

[Build and verification](receipts/verification-r6.md) on dgx4 at
`752b1febd52238f863577521bdfd3164bfc6b02d`. The [packaged image](receipts/image-r6.json)
passed 659 focused tests. One test requires two CUDA devices. All
[14 TP1 smoke answers](receipts/tp1-smoke-r6.json) matched revision 5.

This revision changes one function in the wide draft vocabulary head on
top of revision 5. The package matches the isolated branch at
`c9e64bc9706763da630ce1b6cebf65f9600ffe33`. Paired measurements are in
`experiments/2026-12-30-draft-head-widths-92/` at `7524eebb5f2aabed75e8081e8c23d20b9170b70c`.
The 256-row kernel now loads padding as zeros without rereading the last
real row, requests two blocks per SM, skips empty quarters and puts
blocks for the same vocabulary tile next to one another. The checks
include the 256/257 and 512/513 transitions and go through 640 rows.

The function runs above 128 projected rows in the sharded accelerated
head. Single-stream TP1 does not use it. The per-kernel measurements
cover both machines, with each output compared bitwise to a distinct
64-row kernel. No TP4 service throughput follows from that test.
The maximum number of active sequences, draft policy, weights and
all other runtime settings remain those of revision 5.

## Revision 5

[Build and verification](receipts/verification-r5.md) on dgx4 at
`009da687ea0fb2ce760dfcb6751b7553e191f719`. The [packaged image](receipts/image-r5.json)
passed 635 focused tests. One test requires two CUDA devices. All
[14 TP1 smoke answers](receipts/tp1-smoke-r5.json) matched revision 3.

This is a TP1 integration check on top of revision 3. The packaged
source under packages/spark_ds41 matches the measured experiment at
`fc147e54ff3f1c0408cab644728c9e3f348feb17`. The timing experiment used the r2
image with this package mounted. Keep its two boots distinct from the
packaged smoke. Other topologies have no new runtime qualification.

The runtime counts expert pairs after launch, starts the shared expert
while the host obtains its routes and writes eligible prompt down
projections directly into their output. A prompt alone can take chunks
of up to 61,440 tokens when it has room. The scheduler accounts for the
whole chunk and can pause it for other work. Early dispatch and the
native copy substitution remain off.

The TP1 configuration keeps the 30-copy ceiling. It reserves 5,903
expert slots (6,003 since revision 11) instead of 5,927 to recover about 0.4 GiB of headroom after
startup. The 563 slots available to lend during prefill and the memory
guards stay unchanged. The separate TP1 4K override remains at 5,560.

For two to five eligible misses the reader places the two parts of an
expert together in its request order. This changes neither the weights
nor the number of bytes. The native expert reader uses ABI 15.

After synthetic startup steps, restore the acceptance estimator's initial
state in place so the first user request starts with the intended prior.
The scheduler still learns from real answers.

Revision 4 is a separate check branch. It gave more proposals to
the live cutoff and passed its correctness checks. On the full
sequence it lost time on the eight-request code group. Revision 5
starts at revision 3 and omits that change.

## Revision 3

[Built and verified on dgx4](receipts/verification-r3.md) from
`e1ff9d85a095a53aa0808f5f491e40f50dfb46af`. The [packaged image](receipts/image-r3.json)
passed all 164 targeted tests. [All 14 smoke answers](receipts/tp1-smoke-r3.json)
matched the reference through 138,574 input tokens. The lowest observed
available memory was 3.36 GiB. This checks TP1 integration only.

Two ownership fixes and their regression tests follow r2 at
`2ca30ce13f1`. A completed speculative read can still have an outstanding
owner record. Reusing the slot now retires that record first, so a later
poll cannot publish the old expert over the replacement. A pending read
or an inconsistent claim stops the allocation. In fallback decode the
current layer claims its requested expert before the next layer chooses
victims. The consumer still waits for the read before using the weights.

These changes add no device wait, table scan or new per-slot
storage. The native reader remains at ABI 14. Early dispatch stays off.
The [r2 receipts](receipts/verification.md) describe r2 only.

TP1 now permits up to 30 copy drafts per step, up from 15. This setting
applies to the TP1 profiles that inherit from [tp1.json](tp1.json),
including the isolated smoke profile. Ordinary drafting still starts
with five. The higher limit shortened the copy and edit workload on
both machines. Some ordinary requests took longer. Keep the 15-draft
control when testing that effect separately from the ownership changes.

## Revision 2

**Passed the integration checks and one isolated TP1 start on dgx4.**
The [image](receipts/image.json) was built from
`7cb4bc77cc066cc72ee216ddfced18d67bc8d3df`. The r2 record and receipts
are at `2ca30ce13f1`. Performance and multi-node
qualification remain open.

| Check | Result |
| --- | --- |
| [Source and host](receipts/verification.md) | Fresh preparation reproduced the lock. Release coverage, doctor and build checks passed. Of 1,400 host cases, 1,398 passed on the host and the two skips passed in the image. |
| [GPU and middleware](receipts/gpu.json) | 2,629 passed across 58 files, four skipped. The foreground priority test also passed separately with a cold kernel cache. Prebuilt Engram ABI 10 and expert ABI 14 loaded. |
| [TP1 smoke](receipts/tp1-smoke.json) | All 14 prompt lengths, output lengths and text hash prefixes matched through 138,574 input tokens. Minimum available memory was 3.41 GiB at startup and 3.59 GiB during requests. The floor was 2.6 GiB. |
| [Queue review](receipts/queue.md) | Checked the original queue, then checked the proposed dispositions against the merged source. The original queue is unchanged. |

The first image passed both reader sequence checks. The cold Engram priority
test timed kernel compilation inside a 1.5 s deadline. A diagnostic repeat
took 1.84 s, including 1.65 s of kernel preparation. A second process with
the compiled kernel took 0.032 s. Before enqueueing any reads, r2 prepares
the gather kernel and inputs. It keeps both row caches cold, the 72 background
submissions, the two foreground streams and the original deadline. Only the
test changed in the package. Its new digest requires a new image.

## Scope and checks

Use the 14 shape overlays here and their matching development overlays.
All resolve to `spark-ds41f:exp-candidate-92-r9` with prebuilt native readers.
The [lock](upstreams.lock.json) and [manifest](source-manifest.json) select
vLLM v0.36.0 plus 62 patches. [The series](vllm/series) includes r20's first
61 and adds the long-request middleware. TileLang keeps r20's pin. SparkNet has 19 patches:
r20's 17 and the [two-hop gather](../2026-12-31-two-hop-gather/README.md), which no image has yet.

| Change | Check |
| --- | --- |
| mHC grid barrier | No hang across counter wrap. Match reference values across warps. |
| External KV replay | Align partial hits to scheduler blocks, including sliding windows and prompts of 32,768 and 32,895 tokens. |
| Adaptive offsets | Bound the bonus by live query tokens, suppress empty rows and clear the unused tail. |
| Paused prefill | Preserve the addend and detach or wait for shared DirectMesh storage before reuse. |
| Engram priority and wide decode | Keep both queue priorities and explicit foreground mode in ABI 10. Reset mode for background jobs. Check for waiting work before entering a prefetch, share cancellation atomically across lanes and isolate GPU counters per table. Exercise both release gates. |
| Runaway output | Preserve distinct tool rows and legitimate copies, stop exact repeated suffixes. |
| Ordering at startup | Keep the 50 s worker deadline and 60 s SSH limit. Target only the tagged Python process. Verify the default pool and each swept page size after timeout. Refuse uncertain starts, warn on stop. |
| File-backed copies and bounce rings | Stage mapped data in ordinary CPU memory. Lock rings before registration and unlock after unregistering. |
| PDL overlap | Longer test spin under launch recording. No serving timing change. |
| [API memory](../2026-12-29-api-memory-back/README.md) | Check long and ordinary requests, including streaming and repeated tokenization. |
| [Attention read-ahead](../2026-12-29-read-ahead-in-attention/README.md) | Keep active slots protected, retire L2 marks in stream, test promotion of reads already in flight. |
| [Copy read-ahead](../2026-12-29-copied-text-by-time/README.md) | Test the queue-depth cutoff and learning for experts outside the cache. |
| [Prompt victims](../2026-12-29-prompt-victims-last-step/README.md) | Look ahead eight rows when less than half the experts fit. Watch the first 60 output tokens and the next request after copying. |
| [TP2 memory](../2026-12-29-two-spark-memory-to-slots/README.md) | Direct and switched profiles use 10,900 slots (11,650 since revision 11, of which 400 lend) and 2,467,279,360 KV bytes per rank. Preserve full contexts and per-sequence capacity. TP2 keeps graph 1 for steering and uses 3 for LoRA. TP1 keeps graphs 0 and 3. |
| [Remove unused paths](../2026-12-29-only-ways-left/HANDOFF.md) | Keep leaf-first eviction with a fallback when all leaves are pinned. Exercise sink and vocabulary selection, kernel preparation and unconditional startup ordering. |

## Selection and acceptance

Leave TP2 pair eviction out. The [separate six-boot experiment](../2026-12-29-two-spark-memory-to-slots/results/compare.txt)
found a 14.6% increase in four-stream prose time to first token. Test it separately
with the new slot count. The ring kernel and prefetch changes need their
own engine screen. Draft replay predictions need live confirmation.

Before a freeze, check at least two boots
per shape, both modes of wide determinism, mixed batches, saved ends and
KV restore across a restart. Compare with recorded reference runs using the
pinned Sonar client. Keep all adverse rows, per-boot spreads, swap and startup
memory. Test long prompts, code and prose at one, four and eight streams,
copied text, edits and mixed decode. Require gains beyond repeat variation
without regressions in quality, memory safety or other workloads.
