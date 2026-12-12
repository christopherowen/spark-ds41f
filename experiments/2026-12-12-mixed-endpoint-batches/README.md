# Mixed endpoint batches

Base `571a348d1a3c11b3869bbb629877d8f3bfc1ed1d` on candidate-82. Change
`e008b4b96db3f2afa099be6455c20e4c11f70ca6` tests the interaction between
scheduled endpoint membership and speculative timing across batch changes.

Use the live ID sets for steering and loop dispatch, including when empty.
A loop step increments a per-runtime counter. When the draft manager next
observes elapsed time it can reject an interval spanning any loop work, even
if an intervening step without drafts reset the active flag. Only TP1 with
PP1 can enable online row costs. TP4 continues to use fixed costs.

The synthetic batch uses reordered stock, weightless and looping requests,
unequal query lengths, padding, a resident unscheduled loop, a loop-only
step and slot reuse. The clock test uses synthetic 10, 80 and 11 ms intervals.
Only the middle interval must be discarded. These are test inputs.

## CPU checks

Ran in disposable CPU-only containers on dgx1 using the candidate-82-r12
image. The package at the base matches the image source revision
`473ae68a30d`. Each command below runs from the repository root in zsh.
For the control, include only the tests in the archive. The installed
package then supplies all runtime code.

```sh
git archive e008b4b96db:packages/spark_ds41 tests/models/test_deepseek_v4_1_{loop,glp}.py tests/v1/spec_decode/test_adaptive_verification.py tests/test_loop_endpoint.py | ssh dgx1 'docker run --rm -i --network none --runtime=runc --cpus=2 -e CUDA_VISIBLE_DEVICES="" --entrypoint sh sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -ec "mkdir /tmp/mixed; cd /tmp/mixed; cp -r /usr/local/lib/python3.14/dist-packages/spark_ds41 .; tar xf -; echo \"import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()\" > conftest.py; PYTHONPATH=/tmp/mixed:\$PYTHONPATH python3 -m pytest -q --disable-warnings tests --tb=short -k \"mixed_endpoint or online_cost_skips\""'

git archive e008b4b96db:packages/spark_ds41 spark_ds41/model/{model_state,loop}.py spark_ds41/spec_decode/adaptive_verification.py tests/__init__.py tests/models/__init__.py tests/models/test_deepseek_v4_1_{loop,glp,ced_model}.py tests/v1/spec_decode/test_adaptive_verification.py tests/test_loop_endpoint.py | ssh dgx1 'docker run --rm -i --network none --runtime=runc --cpus=2 -e CUDA_VISIBLE_DEVICES="" --entrypoint sh sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -ec "mkdir /tmp/mixed; cd /tmp/mixed; cp -r /usr/local/lib/python3.14/dist-packages/spark_ds41 .; tar xf -; echo \"import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()\" > conftest.py; PYTHONPATH=/tmp/mixed:\$PYTHONPATH python3 -m pytest -q --disable-warnings tests --tb=short -k \"(test_deepseek_v4_1_ced_model or test_adaptive_verification or test_deepseek_v4_1_glp or test_loop_endpoint or mixed_endpoint or late_admission_per_step or model_state or mixed_batch or ced_per_request or pure_tilelang) and not expert_slot_cache_lookahead\""'
```

| Run | Result |
| --- | --- |
| Initial focused run | Collection failed because vLLM leaves TileLang unbound without CUDA. |
| Focused with explicit TileLang import | 13 passed. |
| Initial image control | 1 passed, 2 failed. The loop counter never advanced and a draft-free tail let loop time into the estimator. |
| Broader run with the stock index access guard | 147 passed, 5 skipped, 2 failed. The archive lacked the CED fixture and the expert cache test queried CUDA capture with no driver. |
| Full selection above with the fixture and the CUDA-dependent expert cache test excluded | 161 passed, 6 skipped, 13 deselected. |
| Final image control above | 1 passed, 2 failed. Stock accessed the host index array and the estimator accepted the contaminated interval. |

`bin/spark doctor` passed using the candidate checkout's site maps after
the new worktree initially lacked maps and the older checkout's maps used
an obsolete GID field. `git diff --check` passed.

The CPU regressions cover graph eligibility and mask transitions with a
stand-in for the row marking kernel. No server, GPU, memory measurement
or benchmark was involved. Mixed loop steps still run eagerly. Actual
graph replay and throughput under concurrent traffic remain unmeasured.
