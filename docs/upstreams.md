# Upstreams and contribution flow

`upstreams.lock.json` is the promoted machine-readable authority. An experimental
cluster profile may select a separate repository-relative lock through
`upstreams_config`; build preparation, doctor and image builds use that lock.
This lets candidates add patches without changing the promoted image identity.
The canonical serving architecture (active from `candidate-78` onward; historical
promoted releases through `spark-ds41f-1126` used `local-inference-lab/vllm`
`integration/karmic-kraken-beta` on the `af1c0149` base image, frozen in
`releases/`) is:

```text
vllm-project/vllm main (canonical upstream)
        + thin seam patch series (config, distributed, worker, scheduler,
          sampler, parser/entrypoint hooks)
        + packages/spark_ds41 wheel (DeepSeek-V4.1 model, TileLang kernels
          end to end, DSpark + CopyDrafter speculative decoding, direct
          O_DIRECT checkpoint loader, contiguous CUDA pool, io_uring expert
          slot cache on TP1/TP2, intra-stage SP,
          Engram projection TP padding and native async rows, TileLang vision
          tower, packed BF16 output head, GLP steering)
                    \
docker.io/vllm/vllm-openai:cu135-nightly (canonical ARM64 CUDA 13.5 / PyTorch 2.16 base)
                    |
tile-ai/tilelang v0.1.16
        + patches (SM120/SM121 block-scaled MMA: MXFP8, FP8 x FP4, MXFP4,
          warp-specialized mbarrier fix, frozen kernel cache / prepare)
christopherowen/dgx-spark-networking (sparknet v0.6.0 + event-driven futex proxy:
        one-shot RoCE collectives, one-shot PP P2P, proxy ABI 10)
                     ---- spark-ds41f:<release>
                    /
NVIDIA/nccl v2.32.3-1
        + its series (IB send-path fence, bidirectional switchless
          rings, balanced channels), replacing the base
          image's nvidia-nccl-cu13 libnccl.so.2

deepseek-ai/DeepSeek-V4.1-Flash-1017 (the recipe's model; unchanged native
        FP8/FP4/BF16 weights; uneven TP shard padding is in serving source)
msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5
        (optional pinned GLP steering vector for deepseek-v4.1-flash-weightless)
```

Canonical `vllm-project/vllm` (`cu135-nightly`) supplies the native CUDA 13.5 /
PyTorch 2.16 runtime foundation directly; all DeepSeek-V4.1 Spark kernels,
direct `O_DIRECT` / `io_uring` loaders, model code, and speculators live in
`packages/spark_ds41/` inside this repository, leaving only thin integration
seam patches against upstream vLLM. Historical locks (`spark-ds41f-1126` and
earlier) remain reproducible from their frozen `releases/` manifests.

## Source map

| Lock key | Canonical upstream | Contribution fork | Purpose |
|---|---|---|---|
| `vllm` | `vllm-project/vllm` (`main`; historical `<= 1126` locks used `local-inference-lab/vllm`) | `christopherowen/vllm` | canonical serving engine + thin seam patches |
| `spark_ds41` | `packages/spark_ds41/` (in this repository) | this repository | standalone wheel: DeepSeek-V4.1 model, TileLang kernels, direct `O_DIRECT` / `io_uring` loaders, DSpark + CopyDrafter, GLP steering |
| `vllm_base_image` | `docker.io/vllm/vllm-openai` | not applicable | official PyTorch/CUDA runtime foundation |
| `cuda_toolkit` | NVIDIA's Ubuntu 24.04 SBSA CUDA apt repository *(historical `1120`–`1126` locks)* | not applicable | SHA-256-locked CUDA `13.5.37` `.deb` layer over `13.0.2` for historical locks; native in `cu135-nightly` |
| `tilelang` | `tile-ai/tilelang` (`v0.1.16` / `main`) | `christopherowen/tilelang` | the kernel compiler, with SM120/SM121 patches |
| `tile_kernels` | `deepseek-ai/TileKernels` (`2.0.0`, locks up to `1209` only) | not applicable | installed in those images and imported by no serving module; not built since `candidate-82` |
| `sparknet` | `christopherowen/dgx-spark-networking` (`v0.9.4` / `main`) | not applicable | one-shot RoCE collectives, DirectMesh RoCE collectives & `torch.distributed` backend, one-shot PP P2P, and event-driven proxy (ABI 10) |
| `nccl` | `NVIDIA/nccl` (`v2.32.3-1`; `v2.30.7-1` on `<= 1126`; optional when retired in favour of `sparknet`) | not created yet | rebuilt for SM121 with switchless-ring patches in locks that list `sources.nccl` |
| `cutlass` | `NVIDIA/cutlass` (`v4.7.1`, historical locks only) | not created yet | SM121 stable-extension headers for historical `runtime-core` builds |
| `cutlass_dsl` | NVIDIA packages on PyPI | not applicable | SHA-256-locked ARM64 CuTe DSL wheel set (historical locks; native in `cu135-nightly`) |
| `torch` | PyTorch's wheel index (`download.pytorch.org/whl/nightly/cu135`) | not applicable | optional wheel lock for non-`cu135-nightly` bases |
| `flashinfer` | `flashinfer-ai/flashinfer` | not created yet | supplied by the runtime base image; tracked for upstream review only |
| `model` | `deepseek-ai/DeepSeek-V4.1-Flash` (`1017` revision) | not applicable | unchanged native FP8/FP4/BF16 model weights and tokenizer |

Four additional pinned dependencies live outside the image build lock because they are
host-side tools or optional runtime weights rather than container image inputs:

- [Sonar](https://github.com/christopherowen/Sonar) (`christopherowen/Sonar`, `main`): the
  benchmark client, pinned in `config/sonar.json` by URL and full revision, checked out on
  first use under `.work/sonar/<revision>`, and shared across every arm a run compares. To
  move the pin, merge the change into Sonar, set the new revision in `config/sonar.json`,
  and record which outputs (suite digests, request payloads, result formats) stay unchanged.
- [dsv41-train](https://github.com/exploitintel/dsv41-train) (`exploitintel/dsv41-train`, `main`,
  MIT): the LoRA trainer behind `bin/spark train` ([training.md](training.md)), pinned in
  `config/trainer.json` by URL, full revision and the tree our
  [patches](../patches/dsv41-train/README.md) produce, and checked out on every node under
  `.work/trainer/` when a session starts. It runs inside the serving image and is not part of it.
- [dgx-spark-memory-saver](https://github.com/christopherowen/dgx-spark-memory-saver): the
  signed DKMS kernel module required on 64 KiB DGX Spark profiles for UVM leaf-table packing
  ([setup.md](setup.md#2-kernel-64-kib-profiles)).
- **GLP steering vector** (`msuiche/DeepSeek-V4.1-Flash-1017-abliterated-cyber-GLP-27-L11-37-a3.5`):
  pinned by repository, commit revision, filename, and SHA-256 in `config/cluster.json` under
  `glp` to serve `deepseek-v4.1-flash-weightless` beside the unchanged stock model.

The URL and full immutable revision in `upstreams.lock.json`, not a directory
name or Docker tag, define identity. The `tracking_ref` says which canonical
branch to inspect for future pulls; it does not float the build.

## Refreshing an upstream

Prepare an isolated tree:

```sh
bin/spark upstream prepare vllm
bin/spark upstream prepare tilelang
bin/spark upstream prepare sparknet
```

The helper clones the canonical repository as `upstream`, adds Christopher's fork
as `origin` when one exists, checks out the full pinned SHA, initializes pinned
submodules where required, applies recorded upstream commits, and then applies
the local series. Worktrees live under ignored `.work/upstreams/`.

To evaluate a newer upstream, create a branch in that prepared tree, rebase the
small patch series, build a new immutable image tag, and record it as an experiment.
Do not advance `upstreams.lock.json` merely because a newer commit exists.

Shared runtime packages move forward, never back. CuTe DSL is used by vLLM,
quack-kernels, FlashInfer, and the cuDNN frontend; the
locked wheel set in
`requirements/cutlass-dsl-aarch64.txt` must satisfy every one of them and must
not be older than the version the vLLM base image installs. When a component
pins an older version, patch the component's pin forward and qualify it rather
than downgrading the others. The image build checks each consumer's declared
requirement and fails on a mismatch.

## Patched release arms

Published release manifests (`manifests/sources/`, `releases/*/source.json`, and
`upstreams.lock.json`) are immutable provenance records. Extending a release profile
with only a rebuilt `container.image` and updated `expected_labels` makes
`build distribute` and `doctor` disagree: `distribute` reads `expected_labels`
from the profile while `doctor` checks the release's `source.json`.

To ship a release plus one or more local patches so `build prepare`, `build image`,
`build distribute`, `cluster sync`, and `doctor` all agree:

1. Create an arm series in `experiments/<dir>/<project>/series` using `include`
   to compose the base series with the extra patch(es):

   ```text
   include ../../../releases/<release>/vllm/series
   0001-local-fix.patch
   ```

2. Copy the release's `upstreams.lock.json` and `source.json` into the arm
   directory, point `source_manifest` and `patch_series` at the arm copies, and set
   `upstreams_config` in the arm profile overlay.
3. Run `bin/spark --cluster-config <profile> build prepare --lock` to compute and
   align `patchset_sha256`, `patch_head`, `expected_tree`, and
   `container.expected_labels` across the arm's lock, manifest, and profile.
4. Build and distribute normally with `bin/spark --cluster-config <profile> build image --apply`
   and `build distribute --apply`.

## Third-party notices and historical locks

Two C/Python loader subsystems inside `packages/spark_ds41/` retain their
required upstream Apache-2.0 copyright and license headers:

- `packages/spark_ds41/spark_ds41/direct_io/` (direct `O_DIRECT` checkpoint loader
  and `io_uring` batching helpers)
- `packages/spark_ds41/spark_ds41/engram_rows/` (`_row_plan.h` and `_reader.c`
  `io_uring` Engram row staging)

Historical locks (`spark-ds41f-1126` and earlier, which used `local-inference-lab/vllm`)
remain reproducible from their frozen `releases/` manifests.

## Contributing back

One conceptual local patch should become one upstream branch and pull request.
Preserve tests and benchmark evidence alongside it. After acceptance:

1. advance the pinned upstream revision to include the merged commit;
2. remove the redundant local patch from `series`;
3. rebuild once and distribute the same digest;
4. reproduce the accepted baseline before promotion.

FlashInfer and CUTLASS have no fork yet: add one only when creating the first
contribution, and do not invent a fork URL or use this deployment repository as
their `origin`.

The GLM switchless repository is recorded as a research reference, not an
upstream. Ideas may be reimplemented and measured, but its topology- and
model-specific patches do not enter our patch stack implicitly.

The complete research-reference watchlist, review questions, and adoption gates
are maintained in [inspiration.md](inspiration.md). Entries under `references` in
`upstreams.lock.json` are deliberately excluded from build preparation.
