# Loop adapter storage after binding

Base `10bb78090df59914611f37e99fdc175b3a96667f` on candidate-82.
Runtime change `b728ef636b0`. The variable is which adapter weights and kernel
shapes survive binding. Keep the fused Q/KV pair, the device entry operands
and the projections the rank executes. Release references to the original
bundle after binding. Keep the original layer IDs and gate digests for TP
verification. Unfused adapters and BF16 shared experts retain their paths.

## Retained storage

The AC7.1 two-pass adapter drops **268 MiB per rank** in unique tensor
storage reachable from the runtime. The original host bundle accounts for
239.859375 MiB, the separate Q and KV copies for 20.5625 MiB and the unused
FP32 entry operands for 7.578125 MiB. The latter two would reside on device
when serving. The control and changed code ran with CPU tensors, the pinned
checkpoint, eight row marks and synthetic layer geometry. This counts
storage, excluding allocator overhead, RSS, cache residency and load peaks.
No serving process, benchmark, or GPU allocation was used.

| TP | Simulated ranks | Before (MiB) | After (MiB) | BF16 shapes removed |
| --- | --- | ---: | ---: | --- |
| 1 | 0 | 389.156 | 121.156 | WO-B and W2 |
| 2 | 0–1 | 352.188 | 84.188 | WO-B and W2 |
| 6 | 0–3 | 333.375 | 65.375 | WO-B and W2 |
| 6 | 4–5 | 304.938 | 36.938 | W2 only, no local attention groups |

The simulated TP6 layer has no shard rotation. The local attention group
count can change by layer with rotation. The removed storage is replicated
and independent of that count. MXFP8 registrations stayed identical.
See [storage.txt](storage.txt) for every shape and rank, base first.

## Reproduction

Run from the repository root in zsh. The digest is the installed r12
image. Both versions use the same dependencies. The first attempt mounted
only the adapter repository and both loads failed because cache symlinks
point outside it. The successful run mounted the six resolved files read-only.

```sh
for rev in 10bb78090df 6d9660f38eb; do
  git archive --add-file=experiments/2026-12-12-loop-memory/storage.py "$rev" packages/spark_ds41/spark_ds41/model/loop.py | ssh dgx1 'cd $HOME/.cache/huggingface/hub/models--JordiHugging--spark-ds41f-loop-adapter/snapshots/59d1f9efeefef075a6047a90985b0b0ae3624ce0/checkpoints/adapter-candidate-7.1 || exit 1; set --; for file in entry.safetensors loop.json {core,coda}/{adapter_config.json,adapter.safetensors}; do set -- "$@" -v "$(readlink -f "$file"):/adapter/$file:ro"; done; docker run --rm -i --network none --runtime=runc --cpus=2 "$@" --entrypoint sh sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -ec "mkdir /tmp/loop-memory; cd /tmp/loop-memory; cp -r /usr/local/lib/python3.14/dist-packages/spark_ds41 .; tar xf -; cp packages/spark_ds41/spark_ds41/model/loop.py spark_ds41/model/; python3 storage.py /adapter"'
done
```

The first loop selection at `b728ef636b0` excluded the CLI subprocess,
offline compiler and CUDA race test and passed 39 tests. The next run at
`6d9660f38eb` loaded TileLang in the CLI subprocess too and passed 40,
with the CUDA race test skipped. The final selection includes the
eight-target regression and offline compilation.

```sh
git archive 25bb377ad55:packages/spark_ds41 spark_ds41/model/{model_state,loop}.py spark_ds41/spec_decode/adaptive_verification.py tests/__init__.py tests/models/__init__.py tests/models/test_deepseek_v4_1_{loop,glp,ced_model}.py tests/v1/spec_decode/test_adaptive_verification.py tests/test_loop_endpoint.py | ssh dgx1 'docker run --rm -i --network none --runtime=runc --cpus=2 -e CUDA_VISIBLE_DEVICES="" --entrypoint sh sha256:faa278ff976e5b414531d25f4bb5ead3b43d2526a6c7f5edae8055090e938f95 -ec "mkdir /tmp/mixed; cd /tmp/mixed; cp -r /usr/local/lib/python3.14/dist-packages/spark_ds41 .; tar xf -; echo \"import vllm.tilelang_utils as tl; tl._ensure_tilelang_imported()\" > sitecustomize.py; PYTHONPATH=/tmp/mixed:\$PYTHONPATH python3 -m pytest -q --disable-warnings tests --tb=short -k \"(test_deepseek_v4_1_loop or test_loop_endpoint) \""'
```

Final result was 42 passed and one skipped, including a successful offline
SM121a compile. The skipped stream race test requires a CUDA device.
`bin/spark doctor` and `git diff --check` passed. No upstream patch series
changed. The checkout has no prepared build context.
