# Candidate 82 quality checks

Base `63d944fbd97`, candidate-82 r12. The functional checks isolate prompt
score containment (#1394), reasoning controls (#1384) and draft starvation
(#1396). The live controls compare the same requests on r13, first at the
default CED replay window and then at 2560 tokens. All raw request bodies,
responses, traces and per-run logs stay on the testbed.

The r12 image under test was
`sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95`.
The original scheduler probe needed `VLLM_TARGET_DEVICE=cpu` in the
GPU-free container. Once selected, the real synchronous and asynchronous
schedulers asserted on final prefill corruption with either prompt score
map. Healthy prompt scores and a fault without prompt scores passed.
The defaults probe retained only temperature and returned two null values
for an Anthropic repetition stop. The sampler disabled a configured budget.

The published changes at `c27e01166f3` passed 137 CPU tests with four
CUDA skips and one CUDA-dependent test deselected. All 12 focused controls
failed on r12. The vLLM preparation reproduced the r12 tree with 20 patches,
then applied 21 patches from the pinned base and reproduced the same new
tree as the working branch. All five prepared upstreams passed build check.
