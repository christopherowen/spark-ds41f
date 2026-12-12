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
The later diagnostic scripts came from published commits. No serving files
were edited in place and the model weights were unchanged.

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

## Live controls

The pinned client is `5b80a1688d4`. RIPAL's original 104,367-token case is
C1 lane 1 task 16 in the r12 greedy run. The reconstruction checked all
54 request message counts without a mismatch. The API run changes streaming
to a single response, records five logprobs and native token IDs, and
sets a seed. All replay output is private. The original task asks to
reverse letters in each of 256 words. The previous remove-vowels rule is
scored separately at the same word positions. Counts for different rules
can overlap.

```sh
D=results/private/c82-quality
B=experiments/2026-12-11-copy-path-band
RAW=results/private/realmark/ripal-c82-r12/r12-t0-t0.json
git show 5b80a1688d46d55762ba8f519eac9bc7b7522639:"$E/canary.py" >"$D/canary.py"
python3 -I "$B/rebuild.py" "$RAW" c=1 1 104367 "$D/104367.json"
bin/spark --cluster-config "$C/tp4.json" cluster start --replace --apply
bin/spark --cluster-config "$C/tp4.json" doctor --live
for case in budgets tools mixed; do python3 -u -I "$D/canary.py" "$case" "$D/base"; done
python3 -I "$B/replay.py" results/private/nan-origin/trace-1209/79532.json --rounds 16 --copies 4 --temperature 1 --label base
python3 -u -I "$D/canary.py" ripal "$D/base" --raw "$RAW" --body "$D/104367.json"
python3 -u -I "$D/canary.py" ripal "$D/base-control" --raw "$RAW" --body "$D/104367.json" --reminder
python3 -u -I "$D/canary.py" loan "$D/base"
```

The first attempt to log the reminder in the base log directory refused
to overwrite the previous log before making a request. The separate
`base-control` path above worked. The first boot passed the live doctor
with an advisory on shard fragmentation on two nodes. Available host
memory after startup was 16.7–18.6 GiB per rank in a point sample.
This is a functional check. No throughput comparison was made.

- The short arithmetic request answered 1517 for budgets 0, 50 and 100.
  It used 0, 30 and 30 reasoning tokens respectively. The explicit repeat
  request stopped with `repetition` after 24 tokens.
- The six #1251 controls returned one correctly formed Shanghai call each
  at the configured GLP strength 2.0. All three aliases matched their
  single-request native IDs in two concurrent launches, and stock and
  weightless still matched after the looping calls finished. Concurrent
  clients alone cannot identify the graph mode on each internal step.
- The private 79,532-token numerical-fault capture returned one consistent well-formed
  path across 16 rounds of four concurrent copies. All 64 had empty sink
  counters. This is a targeted replay. It cannot exclude a rare failure
  after days of use with different weights, as in #1397.
- The 104,367-token greedy call produced exactly the r12 argument bytes,
  including its wrong text. It returned 256 words and the correct ID,
  revision and key. Of those words, 64 matched by position, 186 matched
  vowel removal and 183 matched only vowel removal. Adding a neutral
  user turn produced 244 overlapping words but only 106 in order out of
  257 returned. Restating the actual rule gave 244 in order out of 256
  returned. Both interventions change the prompt and neither was exact.

### Reasoning limits and the greedy loan

The original #1366 request used the stock 1017 model, temperature zero,
low reasoning effort, 32,768 output cap, no explicit seed and the ring's
default top_p of 1.0. Driver 580.178.04. It reached the cap with 32,768
reasoning tokens and no answer. The final 22,897 characters were periodic
with period 15. All reported sink counters were zero. Reasoning SHA-256
`0305d0bfcace8338c63f2bc30619228de535410045d507082eea84ba3340fe5e`.
The original report used a switched fabric and kernel 1025. Reproduction
on the ring establishes that neither is necessary.

The two capped runs both matched the start of the unbounded reasoning.
They returned final answers and both got the balance and interest wrong.

| Reasoning budget | Payment | Balance | Interest |
| --- | ---: | ---: | ---: |
| 8192 | 9979.09 | 655863.78 | 164727.65 |
| 4096 | 9979.09 | 646372.44 | 155621.77 |
| Expected with unrounded intermediates | 9979.09 | 655863.79 | 165110.97 |

The 512-token controls are for cut points only. Greedy 0 and 50,
temperature 0.6 with 50, top-k 20 at temperature 1 with 50, and greedy
with a logit bias at 100 all used exactly the requested reasoning counts.
Four hit the overall 512-token output cap, top-k stopped at 211.
Messages accepted a 1024-token budget (the pinned API minimum), returned
both thinking and text, and finished with `end_turn` at 1090 tokens.

```sh
python3 -u -I - "$D" <<'PY'
import pathlib,runpy,sys,types
d=pathlib.Path(sys.argv[1])
m=runpy.run_path(str(d/"canary.py"))
request=m["request"]
request.__globals__["args"]=types.SimpleNamespace(output=d/"protocol",url="http://127.0.0.1:8000")
(d/"protocol").mkdir(exist_ok=True)
for t,cap,extra in [(0,0,{}),(0,50,{}),(.6,50,{}),(1,50,{"top_k":20}),(0,100,{"logit_bias":{"10":-1}})]:
    payload=m["chat"](m["LOAN"],limit=512,thinking_token_budget=cap,reasoning_effort="high",seed=1209,**extra)
    payload["temperature"]=t
    result=request(f"loan-{t}-{cap}",payload)
    msg=result["choices"][0]["message"]
    print("reasoning chars",len(msg.get("reasoning") or ""), "answer chars",len(msg.get("content") or ""))
body=m["chat"](m["LOAN"],limit=2048,thinking={"type":"enabled","budget_tokens":1024})
body.pop("temperature")
x=request("messages",body,api="messages")
print([(b["type"],len(b.get("thinking",b.get("text","")))) for b in x["content"]])
PY
python3 -u -I - "$D" <<'PY'
import pathlib,runpy,sys,types,re,json
d=pathlib.Path(sys.argv[1])
m=runpy.run_path(str(d/"canary.py"))
request=m["request"]
request.__globals__["args"]=types.SimpleNamespace(output=d/"limits",url="http://127.0.0.1:8000")
(d/"limits").mkdir(exist_ok=True)
original=json.load((d/"base/loan.json").open())["choices"][0]["message"]["reasoning"]
for limit in [8192,4096]:
    payload=m["chat"](m["LOAN"],limit=32768,thinking_token_budget=limit,reasoning_effort="low")
    result=request(f"bounded-{limit}",payload)
    msg=result["choices"][0]["message"]
    text=(msg.get("content") or "").replace(",","")
    values=re.findall(r"(?:PAYMENT|BALANCE_36|INTEREST_36):\s*\$?\s*(\d+\.\d+)",text)
    ok=values==["9979.09","655863.79","165110.97"]
    print("answer values",values,"correct",ok,"same reasoning prefix",original.startswith((msg.get("reasoning") or "").rstrip()),flush=True)
    if ok:break
PY
```

## Paired CED replay

The engine logged 128 rows on the base boot and 2560 on the second.
The weights, image, TP4 shape, stock alias, temperature, seeds and top_p
were matched within each pair. The prompts came from the same
reconstruction with 104,367 prompt tokens. Boot order and prior cache
history differ. This is a one-task diagnostic.

```sh
bin/spark --cluster-config "$E/tp4-ced2560.json" cluster start --replace --apply
bin/spark --cluster-config "$E/tp4-ced2560.json" doctor --live
python3 -u -I "$D/canary.py" ripal "$D/ced" --raw "$RAW" --body "$D/104367.json" --reference "$D/base"
```

Each score lists matching words by position, multiset overlap and the
returned word count, in that order. The target has 256 words. All calls
used the correct tool, record identity and key. None was exact. All
reported token logprobs were finite and aligned by length with native
output token IDs. No sink counters were nonzero.

| Temperature | top_p | Seed | Window 128 | Window 2560 |
| ---: | ---: | ---: | --- | --- |
| 0 | 1 | 1 | 64 / 64 / 256 | 230 / 230 / 256 |
| 1 | 1 | 1 | 107 / 238 / 258 | 106 / 133 / 257 |
| 1 | 1 | 2 | 106 / 121 / 254 | 245 / 245 / 256 |
| 1 | 1 | 3 | 42 / 42 / 255 | 164 / 233 / 261 |
| 1 | 0.95 | 1 | 106 / 242 / 257 | 99 / 126 / 257 |
| 1 | 0.95 | 2 | 106 / 106 / 256 | 245 / 245 / 256 |
| 1 | 0.95 | 3 | 102 / 239 / 257 | 244 / 244 / 256 |

The greedy responses shared 167 IDs. Over that prefix the largest absolute
change in selected logprob was 0.4383. At position 167 (zero based) the
same two leading tokens swapped order. Their logprob gaps were 0.8380 and
1.0847. Later logits are conditioned on different histories. The longer
window reduced positional matches to the old vowel rule from 186 to 14.
The sampled results varied with seed. These comparisons do not support
changing global sampling or CED defaults. A public API comparison would
also require matched checkpoint, prompts, and observable reference scores.

## Tool integrity and repeated reasoning

Between the extended CED run and these controls, all four checkouts
advanced together to `e1a9784f59eb478c26297a6972d045f5c107a708` using
`cluster sync`. The diff from the build revision contains only experiment
files. The image ID stayed the same. The live doctor reported the two
intended differences on their respective boots, the GLP override and
the removal of speculative arguments. No changes were made to defaults.

```sh
bin/spark --cluster-config "$C/tp4.json" cluster sync --revision e1a9784f59eb478c26297a6972d045f5c107a708 --apply
bin/spark --cluster-config "$E/tp4-glp35.json" cluster start --replace --apply
bin/spark --cluster-config "$E/tp4-glp35.json" doctor --live
python3 -u -I "$D/canary.py" tools "$D/glp"
python3 -u "$E/compare_spec.py" replay "$D" glp
python3 -u "$E/compare_spec.py" guarded "$D" glp
bin/spark --cluster-config "$E/tp4-no-spec.json" cluster start --replace --apply
bin/spark --cluster-config "$E/tp4-no-spec.json" doctor --live
python3 -u "$E/compare_spec.py" replay "$D" solo
python3 -u "$E/compare_spec.py" guarded "$D" solo
# Run the saved-response checker from 5ec8340a6f2 or later.
python3 "$E/check_canary.py" "$D/base"
python3 "$E/check_canary.py" "$D/glp" --tools-only
```

- The saved-response checker passed the base run. It correctly failed
  the strength 3.5 negative control. Weightless Max auto generated the
  same malformed tag sequence as #1251. On r13 the content contained the
  inner markup and no parsed call. High auto produced a valid call but
  leaked a DSML wrapper into content. A named function worked. All three
  stock controls retained exactly the same IDs as at 2.0. Keep the 2.0
  recipe. Interpreting malformed text as an executable call would change
  the tool contract.
- On both later boots CED returned to 128. Even with the steering
  setting changed for the other alias, the stock greedy word replay
  matched the base boot on all 702 IDs and selected logprobs. Removing
  speculation also gave the identical 702 IDs and a maximum logprob
  delta of zero.
- For the guarded loan only the request's repetition detector was added,
  with min_count 12, min_pattern_size 5 and max_pattern_size 64. On the
  speculative boot it ended with `repetition_detected` after 16,109 tokens.
  All 33,665 reasoning characters matched the unbounded prefix. There
  was no final answer.
- With speculation disabled, the guarded loan also terminated with
  `repetition_detected` after 16,109 tokens. The reasoning was byte-identical
  (SHA-256 `3b7439eed772911890e981ac1077dafc72748e035097f737fe682518c757e9be`).
  This isolates the failure from draft selection and verification on this
  input. It does not distinguish the effect of target-model arithmetic
  from the checkpoint's own greedy trajectory.

## Scope of the results

The scheduler, API and estimator fixes address reproducible runtime
failures. The stock loan and 104K rewrite remain answer-quality failures.
The paired controls do not establish parity with the hosted API, measure
GPQA, or reproduce a multi-day run on locally modified weights. No change
to the sampling defaults, global CED window, GLP strength, checkpoint or
BF16 rounding follows from these checks. No published baseline changed.

## Production restore

The last controlled request finished before the restore. The head reported
zero waiting and running requests. The production plan showed TP4 unchanged
and a clean preflight. The window restored the coordinated 1209 service.
The early readiness probe during warmup had no HTTP listener yet. Live
doctor passed at 04:59:48 UTC on 2026-12-12 and the window released its
hold. A separate live doctor check matched the promoted recipe with the
existing recommendation to defragment shards on two nodes. The models
endpoint returned the stock and Weightless names. No weight files changed.

```sh
bin/spark --cluster-config config/cluster.json cluster sync --revision 55e1e3c915fc5e3fe674e75171d0998b6421224d --apply
bin/spark --cluster-config config/cluster.json cluster start --replace
python3 scripts/lab.py window close --production-config config/cluster.json
bin/spark --cluster-config config/cluster.json doctor --live
curl -fsS http://127.0.0.1:8000/v1/models
```
