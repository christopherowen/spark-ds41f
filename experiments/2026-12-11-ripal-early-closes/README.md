# RealMark RIPAL early closes on 1209: what in the serving path could cause them

## Question

RIPAL's word-corruption flags at the recipe's sampling (temperature 1.0, top-p 1.0) are early
closes: a submission streams its transformed words, a fragment or a stray `?` or `...` lands
inside a word, and the model closes the `submit_result` call short of its 256 words.
`experiments/2026-12-10-ripal-c4-verification` showed they happen without speculation and never at
temperature 0. That rules out draft verification, not the rest of the serving path. This record
reads the code between the logits and the committed token for anything that could raise the
chance of a tail token above the model's own softmax, and checks the parts it can against the
recorded runs. No new GPU runs: the cluster was held by the NaN hunt
(`experiments/2026-12-11-nan-origin`).

## Evidence used

The 26 RIPAL runs on 1209 already recorded under `results/private/nan-origin/` (23 from
`hunt-1209-deep`, 3 from `hunt-1209-cache`), RIPAL as the NaN hunt runs it (realmark `bf2ea3a`,
seed 42, C=1/2/4, 16 tasks a level, thinking off, tool choice auto, `parallel_tool_calls` false,
no `temperature`, `top_p` or `seed` sent, so the server's 1.0/1.0 apply). The watch arms add
read-only checks and a containment hook; neither touches sampling. Source read from the 1209
image: `spark_ds41` from site-packages, vLLM from `/opt/spark-ds41f/candidate/vllm` (the tree
the image imports), xgrammar 0.2.9.

## What the early closes look like

`early_closes.py` over the 26 runs (`results/private/ripal-early-closes-tally.txt`):

- 61 early closes in 1,248 tasks (4.9%).
- By level: 24 of 416 at C=1, 16 of 416 at C=2, 21 of 416 at C=4. No trend with concurrency.
- By rule: reverse words 35 of 312, pig latin 20 of 312, invert case 5 of 312, remove vowels
  1 of 312. The rules that cut across token boundaries account for 90%.
- They cluster on tasks: C=2 lane 1 task 8 closed early in 6 of 26 runs, C=1 task 16 in 5. Some
  break at the same word run after run (C=4 lane 1 task 2 at word 126 three times, each time
  `fRoS T?` for `FROST`, the alternating-case rule of other tasks).
- No two runs gave the same submission for a rule other than remove vowels, so sampling varies
  from run to run as it should; there is no fixed seed.
- The stream before the close degrades over a few words rather than at one token:
  ` latep`, ` ay`, `b`, `ambo`, `?`; ` e`, `por`, `?`, ` ope`, `?`, ` n`, `ope`.

## Code read, logits to committed token (non-speculative row, temperature 1, top-p 1)

- **Tool-call grammar: not a cause.** The deployment sets `VLLM_ENFORCE_STRICT_TOOL_CALLING`, so
  RIPAL's requests carry xgrammar's `deepseek_v4_1` structural tag at FUNCTION strictness
  (`parallel_tool_calls` false lifts AUTO to FUNCTION). RIPAL's tools are not `strict`, so each
  call's arguments compile against the schema `True`: the call envelope is fixed and a string
  value is free text up to its closer. `grammar_probe.py` builds that tag with the server's own
  functions, compiles it with the full-vocabulary tokenizer info the xgrammar backend uses,
  renders nine recorded submissions (three early closes, six full) as the chat template does and
  steps a matcher through every token. Inside the `text` value the grammar allows 129,279 of
  129,280 tokens at every position (only end-of-sentence is refused) and accepts every recorded
  token (`results/private/nan-origin/grammar/probe-hunt-1.json`).
- **Temperature and top-p: no truncation.** At temperature 1.0 with top-k at the vocabulary size
  and top-p 1.0, `needs_logits_processing` is false (`sampling/sampler.py`,
  `_update_needs_logits_processing`) and `apply_top_k_top_p` returns its input unchanged
  (`sampling/tilelang_topk_topp.py`). No cap, no renormalisation.
- **Logits.** The LM head's BF16 logits are cast to FP32 in the sampling kernel; the vocabulary
  (129,280) divides evenly over four ranks, so there are no padded columns, and columns past it
  are scored -inf. BF16 rounding moves a logit by at most 0.0625 at magnitudes 16 to 32, zero
  mean: a few percent on a token's probability, not the orders of magnitude a stray tail token
  needs.
- **Noise.** Gumbel-max with Philox(request seed, position) per row and the token index per
  column; the uniform is clamped to [4.7e-10, 1 - 2^-24], so the noise stays finite
  (`sampling/tilelang_sampling.py`). Unseeded requests get a seed from a generator that gives
  every TP rank the same value; no noise is reused across rows or steps.
- **Grammar bitmask.** Applied as -inf, before the noise, LSB-first as xgrammar packs it, rows
  keyed by request and position (`vllm/v1/worker/gpu/structured_outputs.py`).
- **Other processors** (logit bias, penalties, bad words, thinking budget, min-p) are off unless a
  request sets them; RIPAL sets none.
- **Sink rejection: the one mechanism that puts a tail token in.** On by default for this model
  (`sampling/sink.py`): when a row's channel 2455 passes 85,000, its sampled token is replaced by
  the next draw of the same Gumbel race, a sample from the model's distribution without that
  token. It fired five times in the 26 runs (rank 0's engine log, and `usage.sink_rejection` on
  the same five requests), and all five were tasks that submitted all 256 words. None of the 61
  early closes had one.
- **1209 against candidate-82 r12.** `tilelang_sampling.py`, `tilelang_topk_topp.py`,
  `tilelang_rejection.py` and `tilelang_structured.py` are byte-identical. The sampling-side
  differences (copy-draft index order, a draft-only temperature scale) act on speculation only.

## Conclusion

1. Nothing between the logits and the committed token makes a tail token likelier than the
   model's softmax at the recipe's sampling: the grammar leaves argument text alone, top-p 1.0
   truncates nothing, the noise is sound, and sink rejection did not touch any early close.
2. The early closes behave like the model's own temperature-1 errors on character-level rewrites:
   independent of concurrency, concentrated on reverse words and pig latin, and on particular
   tasks and source words, with the text degrading over a few words before the model gives up
   and closes the call.
3. What the code cannot show is whether our logits put the same mass on those tail tokens as
   DeepSeek's reference arithmetic does at 82K to 104K tokens of context. Two measurements
   settle it, both in a lab window:
   - RIPAL with `logprobs` and `top_logprobs` in the request body at the recipe's sampling:
     the sampling path is unchanged, and each stray token's own probability is recorded. A
     probability of a few percent at the break is the model's tail. A probability far below
     what the sampled rate implies points at the engine.
   - RIPAL at top-p 0.95 (DeepSeek's setting for its agentic evaluations) against 1.0, three
     runs each, counting early closes and task scores. Changing `generation_defaults` is the
     owner's decision; this measures what it would buy.

## Commands

```sh
# tally over the recorded runs (on dgx1, in results/private/nan-origin)
python3 early_closes.py --sink hunt-1209-deep/engine-final-dgx1.log --sink hunt-1209-cache/sink-so-far.log \
  hunt-1209-deep/hunt-*.json hunt-1209-cache/hunt-*.json
# grammar probe, CPU only, in the 1209 image (dgx4)
docker run --rm --cpus 2 --entrypoint sh -e CUDA_VISIBLE_DEVICES= -v $HF_HUB:$HF_HUB:ro -v /tmp/c/grammar:/g \
  spark-ds41f:1209 -c 'cd /tmp && python3 -I /g/grammar_probe.py <snapshot dir> /g/hunt-1.json /g/out.json'
```
