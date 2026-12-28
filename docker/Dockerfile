# syntax=docker/dockerfile:1.7

# Built by `bin/spark build image` from the contexts that `bin/spark build
# prepare` exports from upstreams.lock.json and patches/*/series.
#
# Supports both canonical vllm-project/vllm + packages/spark_ds41 builds
# (`runtime-core-canonical` on `vllm/vllm-openai:cu135-nightly`, CUDA 13.5,
# PyTorch 2.16, Python 3.14) and historical release locks (e.g. spark-ds41f-1126
# and earlier on the af1c0149 nightly base).
ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:3cf14c52765a0f0c2f09035e05fa79e1e4b2f9788b64afa90fa41c1ff12d29cf
# The stage every builder stage and runtime-core start from: `base`, unless the
# lock lists sources.cuda_toolkit; `bin/spark build image` then selects that
# toolkit's stage (`cuda-13-5`), passes its hash-verified packages as the
# cuda-toolkit-debs context, and sets RUNTIME_CORE_STAGE to the stage that
# re-wires and checks the toolkit on runtime-core (`runtime-core-cuda-13-5`).
# Canonical locks use the native CUDA 13.5 base image with `runtime-core-canonical`.
ARG CUDA_STAGE=base
ARG RUNTIME_CORE_STAGE=runtime-core
# The target image stage (`runtime-tilelang-sparknet` for current locks;
# `runtime-tilelang` for standalone TileLang locks).
# BuildKit builds only the stages the selected target needs.
ARG RUNTIME_STAGE=runtime-tilelang-sparknet
# The stage the TileLang runtime builds on: `runtime-core-canonical` for
# canonical vLLM + spark_ds41 builds, or `runtime-core` / `runtime-core-cuda-13-5`
# for standalone TileLang locks.
ARG TILELANG_BASE_STAGE=runtime-core

# The base image as it is: CUDA 13.0.2 (nvcc/ptxas 13.0.88, libcublasLt 13.1.1.3).
FROM ${BASE_IMAGE} AS base

# CUDA 13.5 (nvcc/ptxas 13.5.37, libcudart 13.5.37, libcublasLt 13.10.0.20) over the
# base image's CUDA 13.0.2, from the lock's packages (requirements/cuda-13-5-sbsa.txt,
# verified by `bin/spark build prepare`). dpkg installs exactly that set with no
# network access, so a dependency the set lacks fails the build. /usr/local/cuda,
# /usr/local/cuda-13 and the pip nvidia/cu13 directory, which libtorch_cuda.so's
# DT_RPATH and cuda.pathfinder search ahead of /usr/local/cuda, are wired to
# /usr/local/cuda-13.5; nvcc reads TOP from its nvcc.profile because it does not
# resolve the nvidia/cu13/bin link it may be called through.
FROM ${BASE_IMAGE} AS cuda-13-5

USER root

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_VERSION=13.5.0 \
    NV_CUDA_CUDART_VERSION=13.5.37-1 \
    NV_CUDA_LIB_VERSION=13.5.0-1 \
    NV_LIBCUBLAS_VERSION=13.10.0.20-1 \
    PATH=/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

RUN --mount=type=bind,from=cuda-toolkit-debs,target=/tmp/cuda-toolkit-debs \
    set -eux; \
    DEBIAN_FRONTEND=noninteractive dpkg -i /tmp/cuda-toolkit-debs/*.deb; \
    test -z "$(dpkg --audit)"; \
    printf '%s\n' \
      '#!/bin/sh' \
      'set -eux' \
      'ln -sfn /usr/local/cuda-13.5 /usr/local/cuda' \
      'ln -sfn /usr/local/cuda-13.5 /usr/local/cuda-13' \
      'ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda' \
      'ln -sfn /usr/local/cuda-13.5 /etc/alternatives/cuda-13' \
      'sed -i "s|^TOP[[:space:]]*=.*|TOP = /usr/local/cuda-13.5|" /usr/local/cuda-13.5/bin/nvcc.profile' \
      'cu13_dir=/usr/local/lib/python3.12/dist-packages/nvidia/cu13' \
      'cuda_lib=/usr/local/cuda-13.5/targets/sbsa-linux/lib' \
      'rm -rf "${cu13_dir}/bin" "${cu13_dir}/nvvm"' \
      'ln -s /usr/local/cuda-13.5/bin "${cu13_dir}/bin"' \
      'ln -s /usr/local/cuda-13.5/nvvm "${cu13_dir}/nvvm"' \
      'for lib in libcublas.so.13 libcublasLt.so.13 libnvblas.so.13 libcudart.so.13 libcudart_static.a libcudadevrt.a libnvJitLink.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.5 libnvptxcompiler_static.a libcurand.so.10; do' \
      '  ln -sfn "${cuda_lib}/${lib}" "${cu13_dir}/lib/${lib}"' \
      'done' \
      'rm -f "${cu13_dir}/lib/libnvrtc-builtins.so.13.0" "${cu13_dir}/lib/libnvrtc-builtins.so.13.2"' \
      'ln -sfn /usr/local/cuda-13.5/nvvm/lib64/libnvvm.so.4.0.0 "${cu13_dir}/lib/libnvvm.so.4"' \
      'ldconfig' \
      > /usr/local/sbin/spark-wire-cuda-13-5; \
    chmod 0755 /usr/local/sbin/spark-wire-cuda-13-5; \
    /usr/local/sbin/spark-wire-cuda-13-5

# torch 2.16.0.dev20261113+cu135 over the CUDA 13.5 stage, from the lock's wheels
# (requirements/torch-2-16-cu135-aarch64.txt, verified by `bin/spark build prepare`):
# torch, every package it requires at the version it requires, and the torchvision,
# torchaudio and torchcodec builds of its date. pip installs exactly that set, with no
# index and no dependency resolution, so a wheel the set lacks fails the import below.
# The set's NCCL is the stock release torch was compiled against; runtime-core replaces
# it with the patched build of the lock's NCCL, which must be that release. The set's
# CUDA libraries are this toolkit's own versions, and nvidia/cu13 is wired to
# /usr/local/cuda-13.5 again so one copy is what torch, nvcc and cuda.pathfinder resolve.
# Every builder stage starts here, so each native extension is built against this torch.
FROM cuda-13-5 AS cuda-13-5-torch-2-16

RUN --mount=type=bind,from=torch-wheels,target=/tmp/torch-wheels \
    set -eux; \
    python3 -m pip install --no-cache-dir --no-index --no-deps --force-reinstall \
      /tmp/torch-wheels/*.whl; \
    /usr/local/sbin/spark-wire-cuda-13-5; \
    python3 -c 'import torch, torchaudio, torchvision; assert torch.__version__ == "2.16.0.dev20261113+cu135", torch.__version__'

FROM ${CUDA_STAGE} AS vllm-native-builder

USER root

COPY --from=vllm-source . /workspace/vllm/
# CUTLASS headers come from a host-side checkout of the tag vLLM pins.
COPY --from=cutlass-source . /workspace/cutlass/
ENV VLLM_CUTLASS_SRC_DIR=/workspace/cutlass

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake \
      git \
    && rm -rf /var/lib/apt/lists/*
ENV TORCH_CUDA_ARCH_LIST=12.1a
ARG VLLM_COMPILE_JOBS=8
ARG VLLM_NVCC_THREADS=2
# Only the two stable extensions are rebuilt; the external projects (DeepGEMM,
# FlashMLA, flash-attention, Triton kernels, ...) produce other native modules
# that are taken prebuilt from the base image. Skip their configure-time
# clones: GitHub intermittently answers anonymous clones from this network with
# 401. A configure retry remains for any residual fetch.
RUN --mount=type=secret,id=github_token,required=false \
    set -eu; \
    if [ -s /run/secrets/github_token ]; then \
      github_auth=$(printf 'x-access-token:%s' "$(cat /run/secrets/github_token)" \
        | base64 | tr -d '\n'); \
      export GIT_CONFIG_COUNT=1; \
      export GIT_CONFIG_KEY_0=http.https://github.com/.extraheader; \
      export GIT_CONFIG_VALUE_0="AUTHORIZATION: basic $github_auth"; \
    fi; \
    python_path=$(python3 -c 'import sys; print(":".join(sys.path))'); \
    sed -i -E 's#^([[:space:]]*)include\(cmake/external_projects/[a-z0-9_]+\.cmake\)#\1message(STATUS "spark: external project skipped")#' \
      /workspace/vllm/CMakeLists.txt; \
    if grep -n 'include(cmake/external_projects/' /workspace/vllm/CMakeLists.txt; then exit 1; fi; \
    grep -q '#define CUTLASS_MAJOR 4' /workspace/cutlass/include/cutlass/version.h; \
    attempt=1; \
    until cmake -S /workspace/vllm -B /tmp/vllm-native -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DVLLM_TARGET_DEVICE=cuda \
      -DVLLM_PYTHON_EXECUTABLE=/usr/bin/python3 \
      "-DVLLM_PYTHON_PATH=$python_path" \
      -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
      -DCMAKE_JOB_POOL_COMPILE:STRING=compile \
      -DCMAKE_JOB_POOLS:STRING=compile=${VLLM_COMPILE_JOBS} \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DNVCC_THREADS=${VLLM_NVCC_THREADS}; do \
      if [ "$attempt" -ge 8 ]; then exit 1; fi; \
      echo "cmake configure attempt $attempt failed; retrying in 45 s"; \
      attempt=$((attempt + 1)); sleep 45; \
    done; \
    cmake --build /tmp/vllm-native -j=${VLLM_COMPILE_JOBS} \
      --target _C_stable_libtorch _moe_C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native \
      --component _C_stable_libtorch; \
    cmake --install /tmp/vllm-native --prefix /opt/vllm-native \
      --component _moe_C_stable_libtorch; \
    test -f /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so; \
    test -f /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so

# NCCL 2.30.7 (the base image's nvidia-nccl-cu13 wheel), rebuilt from the
# pinned release tag with patches/nccl for SM121 only. The runtime stage
# replaces the wheel's libnccl.so.2 with it.
FROM ${CUDA_STAGE} AS nccl-builder

USER root

COPY --from=nccl-source . /workspace/nccl/
ARG NCCL_COMPILE_JOBS=4
RUN set -eux; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    mkdir -p /opt/nccl; \
    cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2; \
    sha256sum /opt/nccl/libnccl.so.2 | cut -d" " -f1 > /opt/nccl/libnccl.so.2.sha256

# TileLang from tile-ai/tilelang with the lock's patch series and its pinned
# submodules, as a wheel for the TileLang kernel backend. TileLang's CUDA
# stubs leave kernel compilation to run time, so no GPU architecture is fixed
# here. The isolated build environment is held to the base image's z3-solver,
# which TileLang links and loads at run time.
FROM ${CUDA_STAGE} AS tilelang-builder

USER root

COPY --from=tilelang-source . /workspace/tilelang/
ARG TILELANG_COMPILE_JOBS=4
RUN set -eux; \
    z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))'); \
    printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt; \
    export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    CMAKE_BUILD_PARALLEL_LEVEL=${TILELANG_COMPILE_JOBS} \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tilelang; \
    ls /opt/tilelang/tilelang-*.whl

# sparknet (christopherowen/dgx-spark-networking): one-shot RoCE collectives,
# PP P2P transport, and event-driven C proxy for DGX Spark.
FROM ${CUDA_STAGE} AS sparknet-builder

COPY --from=sparknet-source . /workspace/sparknet/
RUN python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet && \
    ls /opt/sparknet/dgx_spark_networking-*.whl

# spark_ds41: standalone Spark DS4.1 runtime package (TileLang kernels, DSpark,
# direct io_uring loader, O13 pool, display carve-out, sampler/spec-decode).
FROM ${CUDA_STAGE} AS spark-ds41-builder

COPY --from=spark_ds41-source . /workspace/spark_ds41/
RUN python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/spark_ds41 /workspace/spark_ds41 && \
    ls /opt/spark_ds41/spark_ds41-*.whl

# Core runtime stage: the candidate vLLM tree with its two rebuilt native
# extensions, the patched NCCL and the hash-locked CuTe DSL wheels.
# The TileLang runtime builds directly on this stage.
FROM ${CUDA_STAGE} AS runtime-core

# No usage reporting: vLLM's usage stats (stats.vllm.ai) stay off in every image and
# every container started from it, whatever the deployment's environment.
ENV VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

ARG BASE_IMAGE_NAME=unrecorded
ARG BASE_IMAGE_DIGEST=unrecorded
ARG VLLM_UPSTREAM=unrecorded
ARG VLLM_REF=unrecorded
ARG VLLM_REVISION=unrecorded
ARG VLLM_PATCH_HEAD=unrecorded
ARG VLLM_TREE=unrecorded
ARG NCCL_UPSTREAM=unrecorded
ARG NCCL_REF=unrecorded
ARG NCCL_REVISION=unrecorded
ARG NCCL_PATCH_HEAD=unrecorded
ARG NCCL_TREE=unrecorded
ARG DEPLOYMENT_COMMIT=uncommitted
# NCCL_VERSION_CODE of the lock's NCCL tag; `bin/spark build image` passes it when the
# lock tracks another release than the base image's 2.30.7.
ARG NCCL_VERSION_CODE=23007

LABEL org.opencontainers.image.source="https://github.com/christopherowen/spark-ds41f" \
      org.opencontainers.image.revision="${DEPLOYMENT_COMMIT}" \
      org.opencontainers.image.base.name="${BASE_IMAGE_NAME}" \
      org.opencontainers.image.base.digest="${BASE_IMAGE_DIGEST}" \
      local.spark-ds41f.vllm.upstream="${VLLM_UPSTREAM}" \
      local.spark-ds41f.vllm.ref="${VLLM_REF}" \
      local.spark-ds41f.vllm.revision="${VLLM_REVISION}" \
      local.spark-ds41f.vllm.patch-head="${VLLM_PATCH_HEAD}" \
      local.spark-ds41f.vllm.tree="${VLLM_TREE}" \
      local.spark-ds41f.nccl.upstream="${NCCL_UPSTREAM}" \
      local.spark-ds41f.nccl.ref="${NCCL_REF}" \
      local.spark-ds41f.nccl.revision="${NCCL_REVISION}" \
      local.spark-ds41f.nccl.patch-head="${NCCL_PATCH_HEAD}" \
      local.spark-ds41f.nccl.tree="${NCCL_TREE}"

USER root

COPY --from=vllm-source . /opt/spark-ds41f/candidate/vllm/
COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_C_stable_libtorch.abi3.so \
  /opt/spark-ds41f/candidate/vllm/vllm/_C_stable_libtorch.abi3.so
COPY --from=vllm-native-builder \
  /opt/vllm-native/vllm/_moe_C_stable_libtorch.abi3.so \
  /opt/spark-ds41f/candidate/vllm/vllm/_moe_C_stable_libtorch.abi3.so
COPY --from=cutlass-dsl-wheels . /tmp/cutlass-dsl-wheels/
COPY --from=nccl-builder /opt/nccl/ /opt/spark-ds41f/nccl/
RUN set -eux; \
    target=/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2; \
    test -f "$target"; \
    install -m 0755 /opt/spark-ds41f/nccl/libnccl.so.2 "$target"; \
    rm /opt/spark-ds41f/nccl/libnccl.so.2

# vLLM's direct loader and Engram disk row reader build their io_uring C helpers
# into VLLM_NATIVE_CACHE_DIR below so no compiler runs on first boot.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Keep install-only generated modules and matching native extensions from the
# base install without overwriting any candidate source file, then remove the
# files the candidate deliberately deletes relative to the base image's
# canonical commit (listed by `bin/spark build prepare` from git).
COPY --from=vllm-deletions deleted.txt /tmp/vllm-deleted.txt
RUN set -eux; \
    installed=$(python3 -c \
      'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ds41f/candidate/vllm/vllm/; \
    while read -r relative; do \
      [ -n "$relative" ] || continue; \
      rm -f "/opt/spark-ds41f/candidate/vllm/vllm/$relative"; \
      echo "kept deletion: $relative"; \
    done < /tmp/vllm-deleted.txt; \
    rm -f /tmp/vllm-deleted.txt; \
    test -f /opt/spark-ds41f/candidate/vllm/vllm/third_party/flashmla/flash_mla_interface.py

# The nightly base installs CuTe DSL 4.7.1, which vLLM and quack-kernels require.
# Reinstall the hash-locked wheel set (the same version).
RUN set -eux; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/cutlass-dsl-wheels/*.whl; \
    rm -rf /tmp/cutlass-dsl-wheels
RUN python3 - <<'PY'
import importlib.metadata as metadata

from packaging.requirements import Requirement

# Every package built on CuTe DSL must accept the installed version: a locked
# wheel set older than one consumer's requirement silently breaks that consumer
# (quack-kernels 0.6.5 imports cutlass.base_dsl.enums, new in 4.7).
SHARED = ("nvidia-cutlass-dsl", "quack-kernels")
for consumer in ("vllm", "quack-kernels", "flashinfer-python", "nvidia-cudnn-frontend", "tokenspeed-mla"):
    try:
        requirements = metadata.requires(consumer) or ()
    except metadata.PackageNotFoundError:
        continue
    for raw_requirement in requirements:
        requirement = Requirement(raw_requirement)
        if not requirement.name.startswith(SHARED):
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        installed = metadata.version(requirement.name)
        if requirement.specifier and installed not in requirement.specifier:
            raise RuntimeError(f"{consumer} requires {requirement}, but {installed} is installed")
PY

ENV PYTHONPATH=/opt/spark-ds41f/candidate/vllm
ENV VLLM_NATIVE_CACHE_DIR=/opt/spark-ds41f/native

RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs python3 - <<'PY'
import ctypes
import hashlib
import importlib.metadata as metadata
import os
import subprocess

assert metadata.version("nvidia-cutlass-dsl") == "4.7.1"
import cutlass.base_dsl.enums  # noqa: F401  (quack-kernels, the DS4.1 L2 prefetch)
import quack.compile_utils  # noqa: F401
from vllm.model_executor.model_loader.direct_io import _native as direct_native
from vllm.models.deepseek_v4_1.engram_rows import _native as engram_native

# torch.cuda.nccl.version() reports the NCCL torch was compiled against, so
# ask the installed library itself (NCCL_VERSION_CODE 2.30.7 = 23007).
nccl = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
version = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(version)) == 0
assert version.value == int(os.environ["NCCL_VERSION_CODE"]), version.value
with open(nccl, "rb") as handle:
    built = open("/opt/spark-ds41f/nccl/libnccl.so.2.sha256").read().strip()
    assert hashlib.sha256(handle.read()).hexdigest() == built, "NCCL is not the patched build"
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    with open(f"/opt/spark-ds41f/candidate/vllm/vllm/{name}.abi3.so", "rb") as handle:
        assert handle.read(4) == b"\x7fELF"
for label, mod in (("direct_io", direct_native), ("engram_rows", engram_native)):
    builder = getattr(mod, "prebuild", mod._build)
    native_path = builder()
    linked = subprocess.check_output(["ldd", str(native_path)], text=True)
    assert "liburing.so" in linked, f"{label} was built without io_uring"
print("runtime build checks passed")
PY

# A CUDA 13.5 build's runtime-core (RUNTIME_CORE_STAGE=runtime-core-cuda-13-5): the
# CuTe DSL wheel reinstall above rewrites files in nvidia/cu13 (it put a 13.2
# libnvrtc.so.13 back), so wire it to CUDA 13.5 again, then check the toolchain and
# the libraries torch, cuda.pathfinder and ctypes resolve.
FROM runtime-core AS runtime-core-cuda-13-5

LABEL local.spark-ds41f.cuda.version="13.5.37"

RUN /usr/local/sbin/spark-wire-cuda-13-5
RUN python3 - <<'PY'
import ctypes
import subprocess
from pathlib import Path

from cuda.pathfinder import find_nvidia_binary_utility

for tool in ("nvcc", "ptxas"):
    out = subprocess.check_output([f"/usr/local/cuda/bin/{tool}", "--version"], text=True)
    assert "release 13.5, V13.5.37" in out, out
    resolved = Path(find_nvidia_binary_utility(tool)).resolve()
    assert resolved == Path(f"/usr/local/cuda-13.5/bin/{tool}"), resolved
for lib_path in (
    "/usr/local/cuda/lib64/libcublasLt.so.13",
    "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/libcublasLt.so.13",
):
    assert Path(lib_path).resolve() == Path(
        "/usr/local/cuda-13.5/targets/sbsa-linux/lib/libcublasLt.so.13.10.0.20"
    ), Path(lib_path).resolve()
    assert ctypes.CDLL(lib_path).cublasLtGetVersion() == 131000
for name in ("libcudart.so.13", "libnvrtc.so.13", "libnvJitLink.so.13", "libcublas.so.13"):
    resolved = Path(f"/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib/{name}").resolve()
    assert resolved.is_relative_to("/usr/local/cuda-13.5/targets/sbsa-linux/lib"), resolved
cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.13")
rt_ver = ctypes.c_int()
assert cudart.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) == 0
assert rt_ver.value == 13050, rt_ver.value
print("CUDA 13.5 build checks passed")
PY

# A build with the lock's torch (RUNTIME_CORE_STAGE=runtime-core-cuda-13-5-torch-2-16):
# the installed torch is the lock's, compiled for this toolkit and for the NCCL release
# the patched library is, and it loads that library (libtorch_cuda.so binds NCCL's
# symbols when it loads, so the import fails on a release that lacks one).
FROM runtime-core-cuda-13-5 AS runtime-core-cuda-13-5-torch-2-16

ARG NCCL_VERSION_CODE=23007
LABEL local.spark-ds41f.torch.version="2.16.0.dev20261113+cu135"

RUN python3 - <<'PY'
import ctypes
import os

import torch
import torchaudio  # noqa: F401
import torchvision

assert torch.__version__ == "2.16.0.dev20261113+cu135", torch.__version__
assert torch.version.cuda == "13.5", torch.version.cuda
compiled = torch.cuda.nccl.version()
code = int(os.environ["NCCL_VERSION_CODE"])
assert tuple(compiled[:3]) == (code // 10000, code // 100 % 100, code % 100), (compiled, code)
nccl = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
loaded = [line.split()[-1] for line in open("/proc/self/maps") if "libnccl.so" in line]
assert loaded and set(loaded) == {nccl}, loaded
version = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(version)) == 0 and version.value == code, version.value
boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
assert torchvision.ops.nms(boxes, torch.tensor([1.0, 0.5]), 0.5).tolist() == [0]
print("torch build checks passed")
PY

# Canonical vLLM nightly base (native CUDA 13.5, PyTorch 2.16, CuTe DSL 4.8,
# matching prebuilt vLLM C++ extensions) plus thin vLLM seam patches, rebased
# NCCL and the standalone spark_ds41 wheel. Selected when the lock lists
# spark_ds41 and uses the base image's prebuilt vLLM native extensions.
FROM ${CUDA_STAGE} AS runtime-core-canonical

ENV VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

ARG BASE_IMAGE_NAME=unrecorded
ARG BASE_IMAGE_DIGEST=unrecorded
ARG VLLM_UPSTREAM=unrecorded
ARG VLLM_REF=unrecorded
ARG VLLM_REVISION=unrecorded
ARG VLLM_PATCH_HEAD=unrecorded
ARG VLLM_TREE=unrecorded
ARG NCCL_UPSTREAM=unrecorded
ARG NCCL_REF=unrecorded
ARG NCCL_REVISION=unrecorded
ARG NCCL_PATCH_HEAD=unrecorded
ARG NCCL_TREE=unrecorded
ARG SPARK_DS41_TREE=unrecorded
ARG SPARK_DS41_VERSION=unrecorded
ARG DEPLOYMENT_COMMIT=uncommitted
ARG NCCL_VERSION_CODE=23203

LABEL org.opencontainers.image.source="https://github.com/christopherowen/spark-ds41f" \
      org.opencontainers.image.revision="${DEPLOYMENT_COMMIT}" \
      org.opencontainers.image.base.name="${BASE_IMAGE_NAME}" \
      org.opencontainers.image.base.digest="${BASE_IMAGE_DIGEST}" \
      local.spark-ds41f.vllm.upstream="${VLLM_UPSTREAM}" \
      local.spark-ds41f.vllm.ref="${VLLM_REF}" \
      local.spark-ds41f.vllm.revision="${VLLM_REVISION}" \
      local.spark-ds41f.vllm.patch-head="${VLLM_PATCH_HEAD}" \
      local.spark-ds41f.vllm.tree="${VLLM_TREE}" \
      local.spark-ds41f.nccl.upstream="${NCCL_UPSTREAM}" \
      local.spark-ds41f.nccl.ref="${NCCL_REF}" \
      local.spark-ds41f.nccl.revision="${NCCL_REVISION}" \
      local.spark-ds41f.nccl.patch-head="${NCCL_PATCH_HEAD}" \
      local.spark-ds41f.nccl.tree="${NCCL_TREE}" \
      local.spark-ds41f.spark_ds41.tree="${SPARK_DS41_TREE}" \
      local.spark-ds41f.spark_ds41.version="${SPARK_DS41_VERSION}"

USER root

COPY --from=vllm-source . /opt/spark-ds41f/candidate/vllm/
COPY --from=spark_ds41-source . /opt/spark-ds41f/candidate/spark_ds41/
COPY --from=nccl-builder /opt/nccl/ /opt/spark-ds41f/nccl/
RUN set -eux; \
    target=$(python3 -c 'from pathlib import Path; import nvidia.nccl; print(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")'); \
    test -f "$target"; \
    install -m 0755 /opt/spark-ds41f/nccl/libnccl.so.2 "$target"; \
    rm /opt/spark-ds41f/nccl/libnccl.so.2

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY --from=vllm-deletions deleted.txt /tmp/vllm-deleted.txt
RUN set -eux; \
    installed=$(python3 -c \
      'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ds41f/candidate/vllm/vllm/; \
    while read -r relative; do \
      [ -n "$relative" ] || continue; \
      rm -f "/opt/spark-ds41f/candidate/vllm/vllm/$relative"; \
      echo "kept deletion: $relative"; \
    done < /tmp/vllm-deleted.txt; \
    rm -f /tmp/vllm-deleted.txt

RUN --mount=type=bind,from=spark-ds41-builder,source=/opt/spark_ds41,target=/tmp/spark-ds41-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/spark-ds41-wheels/spark_ds41-*.whl

ENV PYTHONPATH=/opt/spark-ds41f/candidate/vllm
ENV VLLM_NATIVE_CACHE_DIR=/opt/spark-ds41f/native

RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    SPARK_DS41_VERSION=${SPARK_DS41_VERSION} \
    python3 - <<'PY'
import ctypes
import hashlib
import importlib.metadata as metadata
import os
import subprocess
from pathlib import Path

import nvidia.nccl
import torch
from packaging.requirements import Requirement

SHARED = ("nvidia-cutlass-dsl", "quack-kernels")
for consumer in ("vllm", "quack-kernels", "flashinfer-python", "nvidia-cudnn-frontend", "tokenspeed-mla"):
    try:
        requirements = metadata.requires(consumer) or ()
    except metadata.PackageNotFoundError:
        continue
    for raw_requirement in requirements:
        requirement = Requirement(raw_requirement)
        if not requirement.name.startswith(SHARED):
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        installed = metadata.version(requirement.name)
        if requirement.specifier and installed not in requirement.specifier:
            raise RuntimeError(f"{consumer} requires {requirement}, but {installed} is installed")

import cutlass.base_dsl.enums  # noqa: F401
import quack.compile_utils  # noqa: F401

assert metadata.version("spark-ds41") == os.environ["SPARK_DS41_VERSION"]
nccl = str(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")
code = int(os.environ["NCCL_VERSION_CODE"])
compiled = torch.cuda.nccl.version()
assert tuple(compiled[:3]) == (code // 10000, code // 100 % 100, code % 100), (compiled, code)
version = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(version)) == 0
assert version.value == code, version.value
with open(nccl, "rb") as handle:
    built = open("/opt/spark-ds41f/nccl/libnccl.so.2.sha256").read().strip()
    assert hashlib.sha256(handle.read()).hexdigest() == built, "NCCL is not the patched build"
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    with open(f"/opt/spark-ds41f/candidate/vllm/vllm/{name}.abi3.so", "rb") as handle:
        assert handle.read(4) == b"\x7fELF"

from spark_ds41.direct_io import _native as direct_native
from spark_ds41.engram_rows import _native as engram_native
from spark_ds41.expert_slots import _native as expert_slots_native
from spark_ds41.kv_offload import _native as kv_offload_native

for label, mod in (
    ("direct_io", direct_native),
    ("engram_rows", engram_native),
    ("expert_slots", expert_slots_native),
    ("kv_offload", kv_offload_native),
):
    builder = getattr(mod, "prebuild", mod._build)
    native_path = builder()
    linked = subprocess.check_output(["ldd", str(native_path)], text=True)
    assert "liburing.so" in linked, f"{label} was built without io_uring"
print("canonical runtime build checks passed")
PY

RUN python3 - <<'PY'
import glob
import shutil
import sysconfig

pure = sysconfig.get_paths()["purelib"]
for pattern in ("b12x*", "flashinfer/experimental/b12x*"):
    for entry in glob.glob(f"{pure}/{pattern}"):
        shutil.rmtree(entry, ignore_errors=True)
PY

# Canonical vLLM nightly base without NCCL compilation (`TILELANG_BASE_STAGE=runtime-core-canonical-sparknet`,
# selected when `sources.nccl` is omitted from the lock). SparkNet carries every multi-node
# serving and training collective over ConnectX-7 RoCE; the base image's stock nvidia-nccl-cu13
# shared library stays untouched on disk solely to satisfy libtorch_cuda.so's DT_NEEDED linkage.
FROM ${CUDA_STAGE} AS runtime-core-canonical-sparknet

ENV VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

ARG BASE_IMAGE_NAME=unrecorded
ARG BASE_IMAGE_DIGEST=unrecorded
ARG VLLM_UPSTREAM=unrecorded
ARG VLLM_REF=unrecorded
ARG VLLM_REVISION=unrecorded
ARG VLLM_PATCH_HEAD=unrecorded
ARG VLLM_TREE=unrecorded
ARG SPARK_DS41_TREE=unrecorded
ARG SPARK_DS41_VERSION=unrecorded
ARG DEPLOYMENT_COMMIT=uncommitted

LABEL org.opencontainers.image.source="https://github.com/christopherowen/spark-ds41f" \
      org.opencontainers.image.revision="${DEPLOYMENT_COMMIT}" \
      org.opencontainers.image.base.name="${BASE_IMAGE_NAME}" \
      org.opencontainers.image.base.digest="${BASE_IMAGE_DIGEST}" \
      local.spark-ds41f.vllm.upstream="${VLLM_UPSTREAM}" \
      local.spark-ds41f.vllm.ref="${VLLM_REF}" \
      local.spark-ds41f.vllm.revision="${VLLM_REVISION}" \
      local.spark-ds41f.vllm.patch-head="${VLLM_PATCH_HEAD}" \
      local.spark-ds41f.vllm.tree="${VLLM_TREE}" \
      local.spark-ds41f.spark_ds41.tree="${SPARK_DS41_TREE}" \
      local.spark-ds41f.spark_ds41.version="${SPARK_DS41_VERSION}"

USER root

COPY --from=vllm-source . /opt/spark-ds41f/candidate/vllm/
COPY --from=spark_ds41-source . /opt/spark-ds41f/candidate/spark_ds41/

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      liburing-dev liburing2 pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY --from=vllm-deletions deleted.txt /tmp/vllm-deleted.txt
RUN set -eux; \
    installed=$(python3 -c \
      'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent)'); \
    cp -a --no-clobber "$installed"/. /opt/spark-ds41f/candidate/vllm/vllm/; \
    while read -r relative; do \
      [ -n "$relative" ] || continue; \
      rm -f "/opt/spark-ds41f/candidate/vllm/vllm/$relative"; \
      echo "kept deletion: $relative"; \
    done < /tmp/vllm-deleted.txt; \
    rm -f /tmp/vllm-deleted.txt

RUN --mount=type=bind,from=spark-ds41-builder,source=/opt/spark_ds41,target=/tmp/spark-ds41-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/spark-ds41-wheels/spark_ds41-*.whl

ENV PYTHONPATH=/opt/spark-ds41f/candidate/vllm
ENV VLLM_NATIVE_CACHE_DIR=/opt/spark-ds41f/native

RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    SPARK_DS41_VERSION=${SPARK_DS41_VERSION} \
    python3 - <<'PY'
import importlib.metadata as metadata
import os
import subprocess
from pathlib import Path

import torch  # noqa: F401
from packaging.requirements import Requirement

SHARED = ("nvidia-cutlass-dsl", "quack-kernels")
for consumer in ("vllm", "quack-kernels", "flashinfer-python", "nvidia-cudnn-frontend", "tokenspeed-mla"):
    try:
        requirements = metadata.requires(consumer) or ()
    except metadata.PackageNotFoundError:
        continue
    for raw_requirement in requirements:
        requirement = Requirement(raw_requirement)
        if not requirement.name.startswith(SHARED):
            continue
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        installed = metadata.version(requirement.name)
        if requirement.specifier and installed not in requirement.specifier:
            raise RuntimeError(f"{consumer} requires {requirement}, but {installed} is installed")

import cutlass.base_dsl.enums  # noqa: F401
import quack.compile_utils  # noqa: F401

assert metadata.version("spark-ds41") == os.environ["SPARK_DS41_VERSION"]
assert not Path("/opt/spark-ds41f/nccl").exists()
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    with open(f"/opt/spark-ds41f/candidate/vllm/vllm/{name}.abi3.so", "rb") as handle:
        assert handle.read(4) == b"\x7fELF"

from spark_ds41.direct_io import _native as direct_native
from spark_ds41.engram_rows import _native as engram_native
from spark_ds41.expert_slots import _native as expert_slots_native
from spark_ds41.kv_offload import _native as kv_offload_native

for label, mod in (
    ("direct_io", direct_native),
    ("engram_rows", engram_native),
    ("expert_slots", expert_slots_native),
    ("kv_offload", kv_offload_native),
):
    builder = getattr(mod, "prebuild", mod._build)
    native_path = builder()
    linked = subprocess.check_output(["ldd", str(native_path)], text=True)
    assert "liburing.so" in linked, f"{label} was built without io_uring"
print("canonical SparkNet NCCL-free runtime build checks passed")
PY

RUN python3 - <<'PY'
import glob
import shutil
import sysconfig

pure = sysconfig.get_paths()["purelib"]
for pattern in ("b12x*", "flashinfer/experimental/b12x*"):
    for entry in glob.glob(f"{pure}/{pattern}"):
        shutil.rmtree(entry, ignore_errors=True)
PY

# The TileLang kernel backend: the patched TileLang replaces the base image's
# tilelang 0.1.12 (vLLM's pin), without dependencies. The kernels themselves
# are spark_ds41's. Every requirement must already hold; no shared package moves
# back to suit one consumer (docs/upstreams.md). It builds on `TILELANG_BASE_STAGE`,
# set by `bin/spark build image`.
FROM ${TILELANG_BASE_STAGE} AS runtime-tilelang

ARG TILELANG_UPSTREAM=unrecorded
ARG TILELANG_REF=unrecorded
ARG TILELANG_REVISION=unrecorded
ARG TILELANG_PATCH_HEAD=unrecorded
ARG TILELANG_TREE=unrecorded
ARG TILELANG_VERSION=unrecorded

LABEL local.spark-ds41f.tilelang.upstream="${TILELANG_UPSTREAM}" \
      local.spark-ds41f.tilelang.ref="${TILELANG_REF}" \
      local.spark-ds41f.tilelang.revision="${TILELANG_REVISION}" \
      local.spark-ds41f.tilelang.patch-head="${TILELANG_PATCH_HEAD}" \
      local.spark-ds41f.tilelang.tree="${TILELANG_TREE}"

ENV TORCH_DISABLE_NATIVE_JIT=1

RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl && \
    python3 -m pip uninstall --yes tile_kernels
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    TILELANG_VERSION=${TILELANG_VERSION} \
    python3 - <<'PY'
import base64
import csv
import hashlib
import importlib.metadata as metadata
import importlib.util
import io
import os
import zipfile
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

built = {
    "tilelang": os.environ["TILELANG_VERSION"],
}
# The kernels are spark_ds41's: TileKernels is not part of the image.
assert importlib.util.find_spec("tile_kernels") is None, "tile_kernels is installed"
for name, version in built.items():
    installed = metadata.version(name)
    assert installed == version, f"{name} {installed} is installed, expected {version}"
    copies = [d for d in metadata.distributions() if canonicalize_name(d.metadata["Name"] or "") == canonicalize_name(name)]
    assert len(copies) == 1, f"{len(copies)} {name} distributions are installed"
    # Every file of the wheel built above is installed unchanged.
    [wheel] = Path("/tmp/tilelang-wheels").glob(f"{name}-*.whl")
    with zipfile.ZipFile(wheel) as archive:
        record = next(n for n in archive.namelist() if n.endswith(".dist-info/RECORD"))
        for path, digest, _ in csv.reader(io.TextIOWrapper(archive.open(record), "utf-8")):
            if not digest or ".dist-info/" in path or ".data/" in path:
                continue
            algorithm, wanted = digest.split("=", 1)
            data = Path(copies[0].locate_file(path)).read_bytes()
            actual = base64.urlsafe_b64encode(hashlib.new(algorithm, data).digest()).rstrip(b"=").decode()
            assert actual == wanted, f"{name}: installed {path} is not the built file"


def check(consumer: str, raw: str, shared: set[str] | None = None) -> None:
    try:
        requirement = Requirement(raw)
    except InvalidRequirement:
        return
    if shared is not None and canonicalize_name(requirement.name) not in shared:
        return
    if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
        return
    try:
        installed = metadata.version(requirement.name)
    except metadata.PackageNotFoundError:
        raise RuntimeError(f"{consumer} requires {requirement}, which is not installed") from None
    if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
        raise RuntimeError(f"{consumer} requires {requirement}, but {installed} is installed")


for name in built:
    for raw in metadata.requires(name) or ():
        check(name, raw)

# TileLang and CuTe DSL share apache-tvm-ffi: every consumer must accept the
# installed versions. The serving vLLM is the candidate source, so its
# requirements/cuda.txt pins apply rather than the base image's vLLM metadata.
SHARED = {"apache-tvm-ffi", "tilelang"}
for dist in metadata.distributions():
    consumer = canonicalize_name(dist.metadata["Name"] or "")
    if consumer != "vllm":
        for raw in dist.requires or ():
            check(consumer, raw, SHARED)
for line in Path("/opt/spark-ds41f/candidate/vllm/requirements/cuda.txt").read_text().splitlines():
    line = line.split("#", 1)[0].strip()
    if line and not line.startswith("-"):
        check("vllm (requirements/cuda.txt)", line, SHARED)
print("TileLang build checks passed")
PY

# The TileLang runtime with sparknet's collectives. The proxy is built here,
# into SPARKNET_ROCE_CACHE_DIR, so no compiler runs when serving starts; the
# one-shot kernels compile on a node's first prepare into the mounted TileLang
# cache (sparknet 0.4 has TileLang kernels only; earlier pins also had CuTe).
FROM runtime-tilelang AS runtime-tilelang-sparknet

ARG SPARKNET_UPSTREAM=unrecorded
ARG SPARKNET_REF=unrecorded
ARG SPARKNET_REVISION=unrecorded
ARG SPARKNET_PATCH_HEAD=unrecorded
ARG SPARKNET_TREE=unrecorded
ARG SPARKNET_VERSION=unrecorded

LABEL local.spark-ds41f.sparknet.upstream="${SPARKNET_UPSTREAM}" \
      local.spark-ds41f.sparknet.ref="${SPARKNET_REF}" \
      local.spark-ds41f.sparknet.revision="${SPARKNET_REVISION}" \
      local.spark-ds41f.sparknet.patch-head="${SPARKNET_PATCH_HEAD}" \
      local.spark-ds41f.sparknet.tree="${SPARKNET_TREE}"

ENV SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce
RUN --mount=type=bind,from=sparknet-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    python3 -m pip install --no-cache-dir --no-deps /tmp/sparknet-wheels/dgx_spark_networking-*.whl
RUN SPARKNET_VERSION=${SPARKNET_VERSION} python3 - <<'PY'
import importlib.metadata as metadata
import os

installed = metadata.version("dgx-spark-networking")
assert installed == os.environ["SPARKNET_VERSION"], f"sparknet {installed} is installed"
unconditional = [r for r in metadata.requires("dgx-spark-networking") or () if "extra ==" not in r]
assert not unconditional, f"sparknet takes no runtime dependencies: {unconditional}"
from sparknet.oneshot._proxy import load

print("sparknet proxy ABI", load().roce_abi_version())
print("sparknet build checks passed")
PY

# An experiment's runtime without FlashInfer's precompiled kernels (an arm's
# "build": {"flashinfer_kernels": false}): the base image's flashinfer-cubin and
# flashinfer-jit-cache are removed; flashinfer-python stays, since vLLM imports it.
# The image is no smaller, because the base image's layers still hold the files.
FROM runtime-tilelang-sparknet AS runtime-no-flashinfer-kernels

LABEL local.spark-ds41f.flashinfer-kernels="removed"

RUN python3 -m pip uninstall -y flashinfer-cubin flashinfer-jit-cache
RUN python3 - <<'PY'
import importlib.metadata as metadata
import importlib.util

for package, module in (("flashinfer-cubin", "flashinfer_cubin"), ("flashinfer-jit-cache", "flashinfer_jit_cache")):
    try:
        metadata.version(package)
    except metadata.PackageNotFoundError:
        pass
    else:
        raise SystemExit(f"{package} is still installed")
    assert importlib.util.find_spec(module) is None, f"{module} still imports"
print("flashinfer-python", metadata.version("flashinfer-python"), "without its precompiled kernels")
PY

FROM ${RUNTIME_STAGE}
