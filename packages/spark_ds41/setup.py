# SPDX-License-Identifier: Apache-2.0
"""Build spark_ds41, compiling the SM121a prefill CUDA shared library when nvcc is present."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


_CUDA_SOURCES = (
    "spark_ds41/csrc/prefill_attn_wo.cu",
    "spark_ds41/csrc/prefill_moe.cu",
)


def _find_nvcc() -> str | None:
    for candidate in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


class _PrefillCudaBuildExt(build_ext):
    """Compile spark_ds41/_prefill_sm121.so with nvcc when CUDA 13+ is available."""

    def build_extension(self, ext: Extension) -> None:
        if ext.name != "spark_ds41._prefill_sm121":
            super().build_extension(ext)
            return
        nvcc = _find_nvcc()
        if nvcc is None:
            return
        out_path = Path(self.get_ext_fullpath(ext.name))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Emit plain _prefill_sm121.so beside the Python package so ctypes loads
        # it identically regardless of Python ABI suffix.
        so_path = out_path.with_name("_prefill_sm121.so")
        root = Path(__file__).resolve().parent
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            "-gencode",
            "arch=compute_121a,code=sm_121a",
            f"-I{root / 'spark_ds41' / 'csrc'}",
            *(str(root / src) for src in _CUDA_SOURCES),
            "-lcudart",
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)
        if so_path != out_path and out_path.exists():
            out_path.unlink()

    def get_outputs(self) -> list[str]:
        outputs: list[str] = []
        for ext in self.extensions:
            if ext.name == "spark_ds41._prefill_sm121":
                so_path = Path(self.get_ext_fullpath(ext.name)).with_name(
                    "_prefill_sm121.so"
                )
                if so_path.exists():
                    outputs.append(str(so_path))
            else:
                outputs.append(self.get_ext_fullpath(ext.name))
        return outputs


ext_modules = (
    [Extension("spark_ds41._prefill_sm121", sources=[])]
    if _find_nvcc() is not None
    else []
)

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": _PrefillCudaBuildExt},
)
