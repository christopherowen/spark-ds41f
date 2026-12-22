#!/usr/bin/env python3
"""Whether the serving image can run the pinned trainer and serve what it writes.

``bin/spark train gate image`` runs this inside the image, on the CPU: it needs no GPU, no weights
and no cluster window. It imports every name the trainer takes from the image, writes an adapter
of random numbers with the trainer's own exporter, and reads it back with the server's validator.
"""
from __future__ import annotations

import importlib
import subprocess
import sys
import tempfile

NAMES = {
    "spark_ds41.tilelang.norm": ("norm_forward",),
    "spark_ds41.tilelang.pdl": ("per_token_cast",),
    "spark_ds41.tilelang.engram_hash": ("build_geometry", "build_compressed_token_map"),
    "spark_ds41.tilelang.gemm": ("DECODE_ROWS", "SF_BLOCK", "default_config", "mxfp8_gemm", "pack_scale_words",
                                 "scale_words"),
    "tile_kernels.modeling.engram.engram_gate": ("engram_gate",),
}


def missing_names() -> list[str]:
    missing = []
    for module, names in NAMES.items():
        try:
            loaded = importlib.import_module(module)
        except ImportError as error:
            missing.append(f"{module}: {error}")
            continue
        missing.extend(f"{module}.{name}" for name in names if not hasattr(loaded, name))
    return missing


def write_adapter(folder: str) -> None:
    """The adapter a run writes, with random numbers: rank 32, attention layers only."""
    import torch
    from dsv41_train.config import DeepSeekV41Config
    from dsv41_train.model import LoRAAdapter
    from dsv41_train.peft_io import export_peft_adapter
    adapter = LoRAAdapter(DeepSeekV41Config(), rank=32, alpha=64.0, train_unembed=False, device="cpu", seed=0)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for tensor in adapter.parameters():
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * 1e-3)
    export_peft_adapter(adapter, folder)


def main() -> int:
    missing = missing_names()
    for name in missing:
        print(f"the image lacks {name}")
    if missing:
        return 1
    print("image: every name the trainer uses is there")
    with tempfile.TemporaryDirectory() as folder:
        write_adapter(folder)
        done = subprocess.run([sys.executable, "-m", "spark_ds41.model.lora", folder], text=True, capture_output=True)
    print((done.stdout + done.stderr).strip()[-2000:])
    print("adapter: the server " + ("reads the trainer's format" if done.returncode == 0 else "REFUSES the trainer's format"))
    return 1 if done.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
