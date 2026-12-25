# Continue a cached image chat from its exact end

**Status: written, not built, not run on a GPU.** Base commit: `8c6383c8e56` (`exp/2026-12-22-candidate-88-performance`, image `r9e`, frozen as candidate-89).

**One variable:** a request with images may continue from a saved prompt or answer end, and from the decoder's own whole blocks. Both skipped it before. Text requests run the same code as in r9e.

## Why

Since r9c a cached text chat continues from its exact end ([saved-prompt-end](../2026-12-24-saved-prompt-end/README.md)). A chat with one picture in it still went back to a block boundary, and at least 128 tokens, on every later turn, also when that turn was only words.

| Request with an image | r9e computes | Here |
|---|---:|---:|
| The same prompt again | 128 to 383 rows | 2 or 3 rows, or no model pass when it is alone in its step |
| The next chat turn, 128 new tokens or more | the new text and up to 255 cached rows | the new text and up to 5 cached rows |
| The next chat turn, fewer new tokens | 128 to 383 rows in all | the new text and up to 5 cached rows |

Expected, not measured: about 0.1 s less to the first token of each turn. That is what the same change gave text, 0.196 to 0.198 s before and 0.03 to 0.09 s after. Loading, resizing and hashing the pictures takes as long as before. A picture is not encoded again in either build unless a computed row lies in it.

## Why images were left out

`7df11eb437f` restored decoder rows for text prompts only, and its record gives no reason. Its whole blocks are safe with images: vLLM puts each image's hash and place into the hash of every block it touches.

The tail past the last whole block is not hashed. It is compared by token ids, and every position of every image has the id 129264. The smallest image is 184 tokens, so a short question about a picture fits in one 256-token block. With the exclusion simply removed, the same question about another picture of the same size would have got the first picture's answer.

## Change

- `model/saved_ends.py`: an end also keeps which images its tail holds, with their first and last positions. A request shares an end only up to the first image that is not the same one in the same place. Two ends with equal tokens and other images are two ends.
- `model/ced_cache.py`: `_eligible` no longer refuses `mm_features`.

An image's identity is vLLM's own identifier, the one in its block hashes. Nothing changes in the worker, the kernels, vLLM or the recipe. vLLM already encodes an image only when a step computes one of its rows, at any starting row.

LoRA requests, prompt embeddings and prompt log-probabilities stay excluded. There is no switch.

## Checked without a GPU

`test_saved_ends.py` ran on a Mac over vLLM's own cache managers at the pinned commit, with stand-ins for `torch` and for the parts of our vLLM series that cap the replay. Its engine compares the history of every row a step reads, images included.

- 24 of 24 tests pass. New ones: the same tokens with another image, no image, another order or another split; chats that go on after an image; whole blocks with the ends gone; and random chats that swap images on equal tokens.
- Eight deliberate faults in the comparison: seven fail the tests, among them ignoring images, ignoring their place and merging two ends. The eighth drops an image that began before the tail. It changes nothing, because the block hash before the tail already holds that image.
- Putting the exclusion back fails four tests.
- The host test suite: 1,331 tests, no failures.
- `check.py` against a stand-in server: 0 wrong for a correct cache, wrong in all 12 layouts for one that ignores images, and 48 of 48 repeats reported as missed for one that goes back to whole blocks.

## To run

Do none of this on a node while a window or a benchmark is running there, including builds and CPU-only tests.

1. **Build** from the published commit:

   ```bash
   bin/spark --cluster-config experiments/2026-12-24-image-prompt-end/tp4.json build image --apply
   ```

2. **Image tests** (`tests.json`), bundled and run with `scripts/lab.py kernel-local`:

   ```bash
   scripts/release_tests.py bundle experiments/2026-12-24-image-prompt-end/tests.json spark-ds41f:exp-image-prompt-end-r1 ~/spark-lab/bundles/image-prompt-end-tests image-prompt-end
   ```

3. **Gate**: this build with `check.py`, the text check, determinism with and without log-probabilities, and batch invariance. Then r9e with `check.py`, for the difference. r9e exits 1 there because `missed` is not zero; its `wrong` counts must be zero.

   ```bash
   bin/spark candidate queue tp4-ring experiments/2026-12-24-image-prompt-end/gate-tp4.json --apply
   ```

4. **Qualify**: two boots of the `release` and `single-stream` suites, against the recorded r9e runs. They hold no images, so this only shows that text did not move.

   ```bash
   bin/spark candidate queue tp4-ring experiments/2026-12-24-image-prompt-end/qualify-tp4.json --apply
   ```

In the next candidate, take the code commit, add `check.py` to the gate and leave the lock and profiles here behind.

`check.py` asks about a red circle and a blue square of the same size at 12 places in a prompt. Each chat runs alone under its own cache salt, then both run in turns under one salt. The mixed answers must be the ones given alone.

## Reading it

| Result | Do |
|---|---|
| No wrong answers, none missed, `repeat` and `next` first tokens below r9e's | ship |
| `other` is wrong | do not ship: a picture reached another picture's rows |
| `repeat`, `next` or `crowd` is wrong here and not on r9e | do not ship until it is explained |
| `wrong` is not zero on r9e too | not this change: find that first |
| `missed` is not zero | an end was not saved or not found. Safe, but part of the gain is lost |
| `same_answer` is not zero | the model gave both pictures one answer, so that layout proves nothing. Change the question |
| A suite point moves beyond the recorded spread | do not ship until it is explained: text runs the same path plus one empty image compare |

## Runs

None yet.
