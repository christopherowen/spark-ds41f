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

## Revisions and build

The binary under test comes from `ff4b83e03994612369fc3b4573ab6682af3a5228`.
The scheduler fix is `200176e9e2b`, the serving controls are `ffa49a49d7a`,
and the estimator recovery is `c27e01166f3` (PR #1396). The image ID is
`sha256:2faa8b42cac227d6fab250d8697f4fe9d382a47a55f78b1ddbc9fdfe7cebe180`.
The vLLM tree is `b9e1e647e2e21eafc2bda594c9f2ff7f0ef0c94a` and the Spark
tree is `416173c2656ec73ccef8ecc8b1d31df8e5b93bdda38ea625905cad3c188f19ed`.
The later diagnostic scripts were extracted from published commits into
scratch. No server source or model weights were modified on a node.

The first repository test run (`eb85f35d903`) failed one of 996 tests.
Nineteen r11 overlays followed the moving vLLM lock. The old series and
the two original locks are now explicit. The r12 verification overlay
also stays on r12. Both `b02b75c2499` and `ff4b83e0399` passed 996/996.
Use the three-node example map for the isolated unit test checkout.
Use the actual site maps for all node operations.

```sh
C=experiments/2026-10-26-spark-ds41f-candidate/candidate-82
E=experiments/2026-12-12-c82-quality
bin/spark doctor
bin/spark --cluster-config "$C/tp4.json" doctor
# In an isolated checkout during pin generation, then check against the published locks.
bin/spark --cluster-config "$C/image-dgx4.json" build prepare --only vllm --lock
bin/spark --cluster-config "$C/image-dgx4.json" build prepare
bin/spark --cluster-config "$C/image-dgx4.json" build check
git diff --check 63d944fbd97..HEAD
python3 -m unittest discover -s tests -p "test_*.py"
```

## Window and GPU checks

The first open refused the previous diagnostic checkout. Syncing all four
checkouts to `55e1e3c915fc5e3fe674e75171d0998b6421224d` put the production
controller back on main with the same recipe. Window `dgx1-1797049216`
opened after live and idle checks. All four hosts ran 7.0.0-1019-nvidia-64k
on the TP4 ring with the seven pinned adapter files. Build, import and
smoke tests passed. The first sync copied the image to the head but could
not resolve the second node's transfer alias from the build host. The
head continued distribution using the same image ID.

For coordinated operations, inspect the hold, verify ownership, refresh the
lease and review each plan before applying it. The controller on the build
host used the same site maps as the serving group.

```sh
bin/spark --cluster-config config/cluster.json cluster sync --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d --apply
python3 scripts/lab.py window open --production-config config/cluster.json --minutes 0 --note c82-quality-r13
bin/spark --cluster-config config/cluster.json cluster stop --apply --parallel
# Build host
bin/spark --cluster-config "$C/image-dgx4.json" build image --apply
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
# Head
bin/spark --cluster-config "$C/tp4.json" cluster sync --apply
```

The first GPU run had 222 passes, one skip and one failure because the
isolated test directory omitted `tests._triton_refs`. Copying the missing
test helper gave 223 passes and one skip. The two-device local spawn test
needs two visible devices on one host. The separate three-host test below
uses one GPU per process. The activation, routed SwiGLU, CED replay and
dependency tests passed 106 cases with 120 unrelated cases deselected.
The routed tests compare FP8 bytes and scale codes against TileKernels.
The shared expert tests compare the fused operation with separate casts.
These checks do not determine the arithmetic used by a hosted model.

```sh
# R is the isolated published checkout and D is its private log directory.
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro --entrypoint sh sha256:2faa8b42cac227d6fab250d8697f4fe9d382a47a55f78b1ddbc9fdfe7cebe180 -ec '
cp /src/tests/v1/worker/test_gpu_sampler_extensions.py /src/tests/v1/spec_decode/test_rejection_sampler_dead_rows.py /src/tests/v1/core/test_sink_draft_zero.py /src/tests/v1/core/test_repetition_detection_seams.py /src/tests/v1/spec_decode/test_adaptive_verification.py .
mkdir tests
echo "from pkgutil import extend_path; __path__ = extend_path(__path__, __name__)" > tests/__init__.py
cp /src/tests/_triton_refs.py tests/
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -m pytest -q -rs --disable-warnings --tb=short
' >"$D/r13-gpu2.log" 2>&1 || { tail -32 "$D/r13-gpu2.log"; exit 1; }
tail -5 "$D/r13-gpu2.log"
docker run --rm --gpus all --pull=never --network none -e HF_HUB_OFFLINE=1 -w /tmp/qtests -v "$R/packages/spark_ds41":/src:ro --entrypoint sh sha256:2faa8b42cac227d6fab250d8697f4fe9d382a47a55f78b1ddbc9fdfe7cebe180 -ec '
cp -r /src/tests .
cp tests/kernels/moe/test_deepseek_v41_tilelang_moe.py tests/kernels/test_deepseek_v41_tilelang_activation.py tests/kernels/attention/test_deepseek_v41_ced_replay.py tests/models/test_deepseek_v41_ced_receptive_field.py .
echo "import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()" > sitecustomize.py
export PYTHONPATH="/tmp/qtests:/opt/spark-ds41f/candidate/vllm:$PYTHONPATH"
python3 -m pytest -q -rs --disable-warnings --tb=short -k "moe_swiglu_cast or tilelang_activation or ced_replay or ced_receptive_field" test_*.py
' >"$D/r13-ref.log" 2>&1 || { tail -32 "$D/r13-ref.log"; exit 1; }
tail -5 "$D/r13-ref.log"
```
