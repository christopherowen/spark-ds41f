# Candidate 92

This integration starts at [candidate-91 r20](../2026-12-27-candidate-91/README.md)
(`a4c9f246de43a0d8bdbb6a6380bab03613e13c9a`, image
`sha256:c2905f27121e21c48cd42809761013b50584451869d281daade74fa4af7d0d77`).
It tests the interaction of the 17 reviewed changes below. The base, original
profiles, and promoted recipe remain unchanged. The [selection](receipts/selection.json)
records the exact heads. No performance result from a component qualifies this build.

## Revision 2

The first image passed both reader sequence checks. The cold Engram priority
test timed kernel compilation inside a 1.5 s deadline. A diagnostic repeat
took 1.84 s, including 1.65 s of kernel preparation. A second process with
the compiled kernel took 0.032 s. Before enqueueing any reads, r2 prepares
the gather kernel and inputs. It keeps both row caches cold, the 72 background
submissions, the two foreground streams and the original deadline. Only the
test changed in the package. Its new digest requires a new image.

## What to verify

Use the 14 shape overlays here and their matching development overlays.
All resolve to `spark-ds41f:exp-candidate-92-r2` with prebuilt native readers.
The [lock](upstreams.lock.json) and [manifest](source-manifest.json) select
vLLM v0.36.0 plus 62 patches. [The series](vllm/series) includes r20's first
61 and adds the long-request middleware. TileLang and SparkNet keep r20's pins.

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
| [TP2 memory](../2026-12-29-two-spark-memory-to-slots/README.md) | Direct and switched profiles use 10,900 slots and 2,467,279,360 KV bytes per rank. Preserve full contexts and per-sequence capacity. TP2 keeps graph 1 for steering and uses 3 for LoRA. TP1 keeps graphs 0 and 3. |
| [Remove unused paths](../2026-12-29-only-ways-left/HANDOFF.md) | Keep leaf-first eviction with a fallback when all leaves are pinned. Exercise sink and vocabulary selection, kernel preparation and unconditional startup ordering. |

## Selection and acceptance

Leave TP2 pair eviction out. The separate six-boot experiment found a
14.6% increase in four-stream prose time to first token. Test it separately
with the new slot count. The ring kernel and prefetch changes need their
own engine screen. Draft replay predictions need live confirmation.

Before accepting the image, require clean source checks and host tests,
the affected GPU suites, exact smoke answers with at least 2.6 GiB
available on TP1, and no engine errors. Before a freeze, check two boots
per shape, both modes of wide determinism, mixed batches, saved ends and
KV restore across a restart. Compare with recorded reference runs using the
pinned Sonar client. Keep all adverse rows, per-boot spreads, swap and startup
memory. Test long prompts, code and prose at one, four and eight streams,
copied text, edits and mixed decode. Require gains beyond repeat variation
without regressions in quality, memory safety or other workloads.
