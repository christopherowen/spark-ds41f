# SPDX-License-Identifier: Apache-2.0
"""The experts' kernels give the same bits when every -0 among the weights is written as 0.

The 4-bit codes have two zeros. A packed expert needs 2.9% less space if it keeps only one of them. This runs experts of the real checkpoint, some of every
layer, with the kernels and slots that serving uses. Compared are bits: a zero with another sign in the output would fail."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from spark_ds41.expert_slots import packed
from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool, pack_layer_experts

SNAPSHOT = Path(os.environ.get("DS41F_SNAPSHOT", "/none"))
INDEX = SNAPSHOT / "model.safetensors.index.json"
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not INDEX.exists(), reason="needs the checkpoint (DS41F_SNAPSHOT)"),
]

LAYERS = [f"layers.{i}" for i in range(40)] + ["mtp.0", "mtp.1"]
EXPERTS, TOPK, HIDDEN, INTER = 8, 6, 5120, 2304
ROWS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048)


@pytest.fixture(scope="module")
def plan():
    from spark_ds41.tilelang import moe

    plan = moe.MoeExpertsV41Plan(
        EXPERTS, TOPK, HIDDEN, INTER, swiglu_limit=10.0, out_dtype=torch.float32,
        num_slots=3 * EXPERTS, slot_map=True, world_size=1,
    )
    plan.declare_kernels()
    return plan


def _experts(layer: str) -> tuple[torch.Tensor, ...]:
    """The weights and scales of some experts of a layer, as the model's loader stacks them."""
    from safetensors import safe_open

    files = json.loads(INDEX.read_text())["weight_map"]
    opened: dict[str, object] = {}

    def read(name: str) -> torch.Tensor:
        file = files[name]
        if file not in opened:
            opened[file] = safe_open(str(SNAPSHOT / file), framework="pt")
        tensor = opened[file].get_tensor(name)
        return tensor.view(torch.uint8) if name.endswith(".scale") else tensor.view(torch.int8)

    count = sum(n.startswith(f"{layer}.ffn.experts.") and n.endswith(".w1.weight") for n in files)
    chosen = np.random.default_rng(len(layer) + int(layer.split(".")[1])).choice(count, EXPERTS, replace=False)
    part = lambda kind, names: torch.stack([
        torch.cat([read(f"{layer}.ffn.experts.{e}.{n}.{kind}") for n in names]) for e in chosen
    ]).cuda()
    return part("weight", ("w1", "w3")), part("scale", ("w1", "w3")), part("weight", ("w2",)), part("scale", ("w2",))


def _without_minus_zero(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.view(torch.uint8)
    codes = torch.where((codes & 0x0F) == 0x08, codes & 0xF0, codes)
    return torch.where((codes & 0xF0) == 0x80, codes & 0x0F, codes).view(torch.int8)


def _rows(count: int, seed: int) -> torch.Tensor:
    """Rows like those of a step, then some of zeros and some with a single number, where a sum is nothing but zeros."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(count, HIDDEN, device="cuda", generator=gen) * torch.rand(count, 1, device="cuda", generator=gen).mul(6).sub(4).exp2()
    x[1::5] = torch.where(torch.rand_like(x[1::5]) < 0.9, 0.0, x[1::5])
    x[3::5] = 0.0
    single = torch.arange(3, max(count, 4), 10, device="cuda") % count
    x[single, (single * 37) % HIDDEN] = torch.where(single % 20 == 3, 1.0, -1.0)
    return x.to(torch.bfloat16)


@pytest.mark.parametrize("layer", LAYERS)
def test_an_expert_needs_no_sign_on_its_zeros(layer: str, plan, tmp_path: Path):
    from spark_ds41.tilelang import linear

    w13, s13, w2, s2 = _experts(layer)
    n13, n2 = _without_minus_zero(w13), _without_minus_zero(w2)
    changed = ((n13 != w13).float().mean() + (n2 != w2).float().mean()) / 2
    assert 0.05 < changed < 0.25  # of the bytes: about 6% of the weights are -0
    meta = ExpertPackMeta.from_plan(plan)
    packs = [
        pack_layer_experts(tmp_path / f"{name}.bin", meta, *plan.prepare_weights(a, s13, b, s2))
        for name, a, b in (("as-it-is", w13, w2), ("without", n13, n2))
    ]
    # And the same experts from a packed file, which the GPU unpacks into the slots.
    packs.append(Path(shutil.copy(packs[0], tmp_path / "packed.bin")))
    held = packed.write_packed(packs[2])
    print(f"{layer}: {100 * (1 - held.info['packed_bytes'] / held.info['plain_bytes']):.2f}% smaller")
    pool = GlobalExpertSlotPool(meta, total_slots=3 * EXPERTS, half_life_steps=32.0, prefill_protect_rows=8)
    try:
        views = [pool.register_layer(meta=meta, pack_path=p) for p in packs]
        pool.finalize_allocation()
        rng = np.random.default_rng(3)
        for rows in ROWS:
            x = linear.cast_mxfp8(_rows(rows, seed=rows))
            ids = torch.from_numpy(np.argsort(rng.random((rows, EXPERTS)), axis=1)[:, :TOPK].astype(np.int32)).cuda()
            weights = torch.softmax(torch.randn(rows, TOPK, device="cuda"), dim=-1)
            shared = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
            out = []
            for view in views:
                got = torch.full((rows, HIDDEN), torch.nan, dtype=torch.float32, device="cuda")
                view.run(plan, x, ids, weights, got, shared=shared)
                torch.cuda.synchronize()
                out.append(got.view(torch.int32))
            assert torch.isfinite(out[0].view(torch.float32)).all() and out[0].any()
            for name, other in zip(("without the signs", "from the packed file"), out[1:], strict=True):
                differ = int((out[0] != other).sum())
                assert differ == 0, f"{differ} numbers of {layer} differ with {rows} rows {name}"
        # The slots of the packed file hold what those of the plain file without signs do.
        assert pool._mod.stats(pool._reader)["pieces_unpacked"] >= EXPERTS
        for tiles in (pool.w13_tiles, pool.w2_tiles):
            slots = tiles.view(torch.uint8).view(pool.total_slots, -1)
            for expert in range(EXPERTS):
                plain, unpacked = (int(view.expert_to_slot_np[expert]) for view in views[1:])
                assert min(plain, unpacked) >= 0 and torch.equal(slots[plain], slots[unpacked])
    finally:
        pool.close()
