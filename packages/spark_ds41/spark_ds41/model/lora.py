# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang LoRA adapter loader, TP/PP sharder, and runtime for DeepSeek-V4.1.

Supports per-request row-masked execution under a dedicated served model name
(``VLLM_DS41_LORA_MODEL``) alongside stock and optional GLP-steered requests
in one engine, across ``TP = 1..8`` and ``PP = 1, 2``.

When neither ``VLLM_DS41_LORA_DIR`` nor ``VLLM_DS41_LORA_MODEL`` is set,
``create_lora_runtime`` returns ``None`` and no extra GPU memory or TileLang
kernels are allocated or compiled. Setting one without the other fails closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors
from torch import nn

from spark_ds41.direct_io import lora_endpoint
from spark_ds41.tilelang import lora as tilelang_lora

_ACTIVE_LORA_RUNTIME: LoRARuntime | MultiLoRARuntime | None = None

_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:language_model\.)?(?:model\.)?"
    r"(?:layers|blocks)\.(\d+)\.(.+)$"
)
_PEFT_SUFFIX_RE = re.compile(r"^(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$")
_FLAT_SUFFIX_RE = re.compile(r"^(.+)\.lora_([aAbB])$")
_GROUPED_WO_A_RE = re.compile(
    r"^(?:(?:self_attn|attn)(?:\.linears)?\.)?(?:o_a_proj|wo_a)(?:\.g|\.|_)(\d+)$"
)

_MODULE_PATH_TO_ATTR: dict[str, str] = {
    # wq_a
    "self_attn.q_a_proj": "wq_a",
    "attn.q_a_proj": "wq_a",
    "attn.wq_a": "wq_a",
    "attn.linears.wq_a": "wq_a",
    "self_attn.wq_a": "wq_a",
    "q_a_proj": "wq_a",
    "wq_a": "wq_a",
    # wkv
    "self_attn.kv_a_proj_with_mqa": "wkv",
    "attn.kv_a_proj_with_mqa": "wkv",
    "attn.wkv": "wkv",
    "attn.linears.wkv": "wkv",
    "self_attn.wkv": "wkv",
    "kv_a_proj_with_mqa": "wkv",
    "wkv": "wkv",
    # wq_b
    "self_attn.q_b_proj": "wq_b",
    "attn.q_b_proj": "wq_b",
    "attn.wq_b": "wq_b",
    "attn.linears.wq_b": "wq_b",
    "self_attn.wq_b": "wq_b",
    "q_b_proj": "wq_b",
    "wq_b": "wq_b",
    # wo_a (direct 3D grouped tensor form)
    "self_attn.o_a_proj": "wo_a",
    "attn.o_a_proj": "wo_a",
    "attn.wo_a": "wo_a",
    "attn.linears.wo_a": "wo_a",
    "self_attn.wo_a": "wo_a",
    "o_a_proj": "wo_a",
    "wo_a": "wo_a",
    # wo_b
    "self_attn.o_b_proj": "wo_b",
    "self_attn.o_proj": "wo_b",
    "self_attn.wo_b": "wo_b",
    "attn.o_b_proj": "wo_b",
    "attn.o_proj": "wo_b",
    "attn.wo_b": "wo_b",
    "attn.linears.wo_b": "wo_b",
    "o_b_proj": "wo_b",
    "o_proj": "wo_b",
    "wo_b": "wo_b",
    # w1 (shared_experts or dense MLP gate_proj)
    "mlp.shared_experts.gate_proj": "w1",
    "mlp.gate_proj": "w1",
    "ffn.shared_experts.w1": "w1",
    "ffn.shared_experts.gate_proj": "w1",
    "ffn.w1": "w1",
    "ffn.gate_proj": "w1",
    "ffn.shexp_w1": "w1",
    "shared_experts.gate_proj": "w1",
    "shexp_w1": "w1",
    "gate_proj": "w1",
    "w1": "w1",
    # w3 (shared_experts or dense MLP up_proj)
    "mlp.shared_experts.up_proj": "w3",
    "mlp.up_proj": "w3",
    "ffn.shared_experts.w3": "w3",
    "ffn.shared_experts.up_proj": "w3",
    "ffn.w3": "w3",
    "ffn.up_proj": "w3",
    "ffn.shexp_w3": "w3",
    "shared_experts.up_proj": "w3",
    "shexp_w3": "w3",
    "up_proj": "w3",
    "w3": "w3",
    # w2 (shared_experts or dense MLP down_proj)
    "mlp.shared_experts.down_proj": "w2",
    "mlp.down_proj": "w2",
    "ffn.shared_experts.w2": "w2",
    "ffn.shared_experts.down_proj": "w2",
    "ffn.w2": "w2",
    "ffn.down_proj": "w2",
    "ffn.shexp_w2": "w2",
    "shared_experts.down_proj": "w2",
    "shexp_w2": "w2",
    "down_proj": "w2",
    "w2": "w2",
}

_ALL_ATTRS = ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2")


def get_active_lora_runtime() -> LoRARuntime | MultiLoRARuntime | None:
    return _ACTIVE_LORA_RUNTIME


def set_active_lora_runtime(
    runtime: LoRARuntime | MultiLoRARuntime | None,
) -> None:
    global _ACTIVE_LORA_RUNTIME
    _ACTIVE_LORA_RUNTIME = runtime


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LoRAConfig:
    lora_dir: str
    lora_model: str

    @classmethod
    def from_env(cls) -> LoRAConfig | None:
        lora_dir = lora_endpoint.lora_dir()
        lora_model = lora_endpoint.lora_model()
        if lora_dir is None and lora_model is None:
            return None
        if lora_dir is None or lora_model is None:
            raise ValueError(
                "LoRA adapter requires both VLLM_DS41_LORA_DIR (the adapter "
                "directory) and VLLM_DS41_LORA_MODEL (the served model name), "
                f"not VLLM_DS41_LORA_DIR={lora_dir!r} and "
                f"VLLM_DS41_LORA_MODEL={lora_model!r}"
            )
        return cls(lora_dir=lora_dir, lora_model=lora_model)

    @classmethod
    def from_env_all(cls) -> tuple[LoRAConfig, ...]:
        entries = lora_endpoint.lora_entries()
        if not entries:
            return ()
        return tuple(
            cls(lora_dir=entry["dir"], lora_model=entry["model"])
            for entry in entries
        )


_SP_SUPPORTED_ATTRS = frozenset({"wq_a", "wkv", "wq_b", "wo_b"})


@dataclass(frozen=True)
class SPLoRALayout:
    """Canonical per-layer SP attention geometry exposed by ``DeepseekV4Attention``."""

    rank_groups: tuple[int, ...] = ()
    full_heads: bool = False
    attn_perm: tuple[int, ...] = ()
    padded_groups: int = 0
    total_heads: int = 0
    total_groups: int = 0


@dataclass
class LayerLoRA:
    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def shexp_w2(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.w2

    def has_attn_lora(self) -> bool:
        return any(
            x is not None
            for x in (self.wq_a, self.wq_b, self.wkv, self.wo_a, self.wo_b)
        )

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))

    def has_mlp_lora(self) -> bool:
        return self.has_shared_expert_lora()

    def supports_sp_prefill(self) -> bool:
        """Whether every adapted target on this layer runs under SP prefill."""
        names = self.target_names()
        return bool(names) and all(name in _SP_SUPPORTED_ATTRS for name in names)

    def target_names(self) -> list[str]:
        names: list[str] = []
        for attr in _ALL_ATTRS:
            if getattr(self, attr) is not None:
                names.append(attr)
        return names


@dataclass
class LoRAAdapterBundle:
    layers: dict[int, LayerLoRA]
    lora_rank: int
    lora_alpha: float
    lora_scale: float
    hidden_size: int | None
    target_modules: tuple[str, ...]
    fan_in_fan_out: bool = False
    adapter_sha256: str | None = None
    source_path: str = ""


def _canonical_target(name: str) -> str:
    attr = _MODULE_PATH_TO_ATTR.get(name)
    if attr is None:
        raise ValueError(f"unsupported LoRA target module {name!r}")
    return attr


def _orient_lora_pair(
    raw_a: torch.Tensor,
    raw_b: torch.Tensor,
    *,
    expected_rank: int,
    is_peft_weight: bool,
    fan_in_fan_out: bool,
    grouped: bool,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_ndim = 3 if grouped else 2
    if raw_a.ndim != expected_ndim or raw_b.ndim != expected_ndim:
        raise ValueError(
            f"{label}: expected {expected_ndim}D LoRA tensors, got "
            f"{tuple(raw_a.shape)} and {tuple(raw_b.shape)}"
        )
    a_f = raw_a.to(torch.float32)
    b_f = raw_b.to(torch.float32)
    if not torch.isfinite(a_f).all() or not torch.isfinite(b_f).all():
        raise ValueError(f"{label}: non-finite LoRA tensor values")

    if grouped:
        if a_f.shape[0] != b_f.shape[0] or a_f.shape[0] <= 0:
            raise ValueError(
                f"{label}: grouped LoRA group count mismatch "
                f"{tuple(a_f.shape)} vs {tuple(b_f.shape)}"
            )
        peft_match = a_f.shape[1] == expected_rank and b_f.shape[2] == expected_rank
        native_match = a_f.shape[2] == expected_rank and b_f.shape[1] == expected_rank
        if is_peft_weight:
            if fan_in_fan_out and native_match and not peft_match:
                a_out, b_out = a_f.contiguous(), b_f.contiguous()
            elif peft_match:
                a_out = a_f.transpose(1, 2).contiguous()
                b_out = b_f.transpose(1, 2).contiguous()
            else:
                raise ValueError(
                    f"{label}: PEFT grouped LoRA shapes {tuple(a_f.shape)} / "
                    f"{tuple(b_f.shape)} incompatible with rank r={expected_rank}"
                )
        else:
            if native_match:
                a_out, b_out = a_f.contiguous(), b_f.contiguous()
            elif peft_match:
                a_out = a_f.transpose(1, 2).contiguous()
                b_out = b_f.transpose(1, 2).contiguous()
            else:
                raise ValueError(
                    f"{label}: grouped LoRA shapes {tuple(a_f.shape)} / "
                    f"{tuple(b_f.shape)} incompatible with rank r={expected_rank}"
                )
        if a_out.shape[2] != expected_rank or b_out.shape[1] != expected_rank:
            raise ValueError(
                f"{label}: oriented grouped shapes {tuple(a_out.shape)} / "
                f"{tuple(b_out.shape)} disagree with r={expected_rank}"
            )
        return a_out, b_out

    peft_match = a_f.shape[0] == expected_rank and b_f.shape[1] == expected_rank
    native_match = a_f.shape[1] == expected_rank and b_f.shape[0] == expected_rank
    if is_peft_weight:
        if fan_in_fan_out and native_match and not peft_match:
            a_out, b_out = a_f.contiguous(), b_f.contiguous()
        elif peft_match:
            a_out = a_f.t().contiguous()
            b_out = b_f.t().contiguous()
        else:
            raise ValueError(
                f"{label}: PEFT LoRA shapes {tuple(a_f.shape)} / "
                f"{tuple(b_f.shape)} incompatible with rank r={expected_rank}"
            )
    else:
        if native_match:
            a_out, b_out = a_f.contiguous(), b_f.contiguous()
        elif peft_match:
            a_out = a_f.t().contiguous()
            b_out = b_f.t().contiguous()
        else:
            raise ValueError(
                f"{label}: LoRA shapes {tuple(a_f.shape)} / "
                f"{tuple(b_f.shape)} incompatible with rank r={expected_rank}"
            )
    if a_out.shape[1] != expected_rank or b_out.shape[0] != expected_rank:
        raise ValueError(
            f"{label}: oriented shapes {tuple(a_out.shape)} / "
            f"{tuple(b_out.shape)} disagree with r={expected_rank}"
        )
    return a_out, b_out


def _validate_layer_lora(
    ll: LayerLoRA,
    *,
    hidden_size: int | None,
    expected_rank: int,
    label: str,
) -> int | None:
    inferred_hidden = hidden_size
    for site in ("wq_a", "wq_b", "wkv", "wo_b", "w1", "w3", "w2"):
        pair = getattr(ll, site)
        if pair is None:
            continue
        a, b = pair
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != expected_rank or b.shape[0] != expected_rank:
            raise ValueError(
                f"{label}.{site}: invalid LoRA shapes {tuple(a.shape)} vs "
                f"{tuple(b.shape)} for rank={expected_rank}"
            )
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f"{label}.{site}: non-finite LoRA tensor values")
    if ll.wo_a is not None:
        a_g, b_g = ll.wo_a
        if (
            a_g.ndim != 3
            or b_g.ndim != 3
            or a_g.shape[0] != b_g.shape[0]
            or a_g.shape[2] != expected_rank
            or b_g.shape[1] != expected_rank
        ):
            raise ValueError(
                f"{label}.wo_a: invalid grouped LoRA shapes "
                f"{tuple(a_g.shape)} vs {tuple(b_g.shape)} for rank={expected_rank}"
            )
        if not torch.isfinite(a_g).all() or not torch.isfinite(b_g).all():
            raise ValueError(f"{label}.wo_a: non-finite LoRA tensor values")

    for in_hidden_site in ("wq_a", "wkv", "w1", "w3"):
        p = getattr(ll, in_hidden_site)
        if p is not None:
            d = int(p[0].shape[0])
            if inferred_hidden is None:
                inferred_hidden = d
            elif d != inferred_hidden:
                raise ValueError(
                    f"{label}.{in_hidden_site}: A input dim {d} != hidden_size {inferred_hidden}"
                )
    for out_hidden_site in ("wo_b", "w2"):
        p = getattr(ll, out_hidden_site)
        if p is not None:
            d = int(p[1].shape[1])
            if inferred_hidden is None:
                inferred_hidden = d
            elif d != inferred_hidden:
                raise ValueError(
                    f"{label}.{out_hidden_site}: B output dim {d} != hidden_size {inferred_hidden}"
                )
    if ll.wq_a is not None and ll.wq_b is not None:
        if ll.wq_a[1].shape[1] != ll.wq_b[0].shape[0]:
            raise ValueError(
                f"{label}: wq_a output {ll.wq_a[1].shape[1]} != wq_b input {ll.wq_b[0].shape[0]}"
            )
    if ll.wo_a is not None and ll.wo_b is not None:
        wo_a_out = int(ll.wo_a[1].shape[0]) * int(ll.wo_a[1].shape[2])
        if wo_a_out != int(ll.wo_b[0].shape[0]):
            raise ValueError(
                f"{label}: wo_a total output {wo_a_out} != wo_b input {ll.wo_b[0].shape[0]}"
            )
    if ll.w1 is not None and ll.w3 is not None:
        if ll.w1[1].shape[1] != ll.w3[1].shape[1]:
            raise ValueError(
                f"{label}: w1 output {ll.w1[1].shape[1]} != w3 output {ll.w3[1].shape[1]}"
            )
    if ll.w2 is not None:
        for gate_site in ("w1", "w3"):
            gp = getattr(ll, gate_site)
            if gp is not None and gp[1].shape[1] != ll.w2[0].shape[0]:
                raise ValueError(
                    f"{label}: {gate_site} output {gp[1].shape[1]} != w2 input {ll.w2[0].shape[0]}"
                )
    return inferred_hidden


def load_lora_bundle(
    path: str | Path,
    *,
    expected_hidden_size: int | None = None,
    num_layers: int | None = None,
) -> LoRAAdapterBundle:
    """Load and fail-closed validate a PEFT or flat safetensors LoRA directory."""
    adapter_dir = Path(path)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"{adapter_dir}: missing adapter_config.json"
        )
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        alt = adapter_dir / "adapter.safetensors"
        if alt.is_file():
            st_path = alt
        else:
            raise FileNotFoundError(
                f"{adapter_dir}: missing adapter_model.safetensors (or adapter.safetensors)"
            )

    cfg = json.loads(cfg_path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_path}: adapter_config.json must be a JSON object")

    raw_r = cfg.get("r", cfg.get("rank"))
    if isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r <= 0:
        raise ValueError(f"{cfg_path}: 'r' (rank) must be a positive int, got {raw_r!r}")
    rank = int(raw_r)

    if "lora_alpha" in cfg and cfg["lora_alpha"] is not None:
        raw_alpha = cfg["lora_alpha"]
        if (
            isinstance(raw_alpha, bool)
            or not isinstance(raw_alpha, (int, float))
            or not math.isfinite(raw_alpha)
            or raw_alpha < 0
        ):
            raise ValueError(
                f"{cfg_path}: 'lora_alpha' must be a finite number >= 0, got {raw_alpha!r}"
            )
        lora_alpha = float(raw_alpha)
        lora_scale = lora_alpha / float(rank)
    elif "lora_scale" in cfg and cfg["lora_scale"] is not None:
        raw_scale = cfg["lora_scale"]
        if (
            isinstance(raw_scale, bool)
            or not isinstance(raw_scale, (int, float))
            or not math.isfinite(raw_scale)
            or raw_scale < 0
        ):
            raise ValueError(
                f"{cfg_path}: 'lora_scale' must be a finite number >= 0, got {raw_scale!r}"
            )
        lora_scale = float(raw_scale)
        lora_alpha = lora_scale * float(rank)
    else:
        lora_scale = 1.0
        lora_alpha = float(rank)

    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))

    sha_val = cfg.get("adapter_sha256")
    actual_sha: str = _file_sha256(st_path)
    if sha_val is not None:
        if not isinstance(sha_val, str) or not sha_val.strip():
            raise ValueError(f"{cfg_path}: invalid adapter_sha256 {sha_val!r}")
        if actual_sha != sha_val.strip().lower():
            raise ValueError(
                f"{st_path}: SHA-256 {actual_sha} disagrees with "
                f"adapter_config.json ({sha_val})"
            )

    declared_targets_raw = cfg.get("target_modules", cfg.get("targets"))
    allowed_attrs: set[str] | None = None
    if declared_targets_raw is not None:
        if isinstance(declared_targets_raw, str):
            declared_targets_list = [declared_targets_raw]
        elif isinstance(declared_targets_raw, list):
            declared_targets_list = list(declared_targets_raw)
        else:
            raise ValueError(
                f"{cfg_path}: target_modules must be a list or string, "
                f"got {type(declared_targets_raw).__name__}"
            )
        allowed_attrs = {_canonical_target(str(t)) for t in declared_targets_list}

    declared_layers_raw = cfg.get("adapter_layers", cfg.get("layers"))
    declared_layers: list[int] | None = None
    if declared_layers_raw is not None:
        if not isinstance(declared_layers_raw, list):
            raise ValueError(f"{cfg_path}: layers/adapter_layers must be a list")
        declared_layers = [int(x) for x in declared_layers_raw]

    cfg_hidden = cfg.get("hidden_size", cfg.get("hidden"))
    inferred_hidden: int | None = expected_hidden_size
    if cfg_hidden is not None:
        if isinstance(cfg_hidden, bool) or not isinstance(cfg_hidden, int) or cfg_hidden <= 0:
            raise ValueError(f"{cfg_path}: invalid hidden_size {cfg_hidden!r}")
        if inferred_hidden is not None and cfg_hidden != inferred_hidden:
            raise ValueError(
                f"{cfg_path}: hidden_size {cfg_hidden} != expected {inferred_hidden}"
            )
        inferred_hidden = int(cfg_hidden)

    wo_a_groups_cfg = cfg.get("wo_a_groups")
    tensors = load_safetensors(str(st_path))
    if not tensors:
        raise ValueError(f"{st_path}: safetensors file is empty")

    # Collect raw A/B pairs per (layer_id, attr) and per-group wo_a.
    # Value tuple: (tensor, is_peft_weight)
    flat_pairs: dict[tuple[int, str], dict[str, tuple[torch.Tensor, bool]]] = {}
    wo_a_group_pairs: dict[tuple[int, int], dict[str, tuple[torch.Tensor, bool]]] = {}

    for key, tensor in tensors.items():
        m_layer = _LAYER_KEY_RE.match(key)
        if m_layer is None:
            raise ValueError(f"{st_path}: unsupported LoRA tensor key {key!r}")
        layer_id = int(m_layer.group(1))
        rest = m_layer.group(2)

        m_peft = _PEFT_SUFFIX_RE.match(rest)
        if m_peft is not None:
            mod_path, side, is_peft = m_peft.group(1), m_peft.group(2), True
        else:
            m_flat = _FLAT_SUFFIX_RE.match(rest)
            if m_flat is None:
                raise ValueError(f"{st_path}: unsupported LoRA tensor suffix in {key!r}")
            mod_path, side, is_peft = (
                m_flat.group(1),
                m_flat.group(2).upper(),
                False,
            )

        m_grp = _GROUPED_WO_A_RE.match(mod_path)
        if m_grp is not None:
            grp_idx = int(m_grp.group(1))
            slot = wo_a_group_pairs.setdefault((layer_id, grp_idx), {})
            if side in slot:
                raise ValueError(
                    f"{st_path}: duplicate wo_a group {grp_idx} {side} tensor for layer {layer_id}"
                )
            slot[side] = (tensor, is_peft)
            continue

        attr = _MODULE_PATH_TO_ATTR.get(mod_path)
        if attr is None:
            raise ValueError(
                f"{st_path}: unsupported LoRA target module {mod_path!r} (key {key!r})"
            )
        slot = flat_pairs.setdefault((layer_id, attr), {})
        if side in slot:
            raise ValueError(
                f"{st_path}: duplicate {attr} {side} tensor for layer {layer_id}"
            )
        slot[side] = (tensor, is_peft)

    all_layer_ids = sorted(
        {lid for lid, _ in flat_pairs} | {lid for lid, _ in wo_a_group_pairs}
    )
    if not all_layer_ids:
        raise ValueError(f"{st_path}: no LoRA layer tensors found")
    if declared_layers is not None and sorted(set(declared_layers)) != all_layer_ids:
        raise ValueError(
            f"{adapter_dir}: loaded layers {all_layer_ids} disagree with "
            f"adapter_config.json {sorted(set(declared_layers))}"
        )

    layers: dict[int, LayerLoRA] = {}
    seen_attrs: set[str] = set()
    for lid in all_layer_ids:
        if num_layers is not None and not (0 <= lid < num_layers):
            raise ValueError(
                f"{adapter_dir}: layer index {lid} out of range [0, {num_layers})"
            )
        ll = LayerLoRA()
        for attr in _ALL_ATTRS:
            if (lid, attr) not in flat_pairs:
                continue
            slot = flat_pairs[(lid, attr)]
            if "A" not in slot or "B" not in slot:
                raise ValueError(
                    f"{st_path}: incomplete LoRA pair for layer {lid}.{attr}"
                )
            raw_a, peft_a = slot["A"]
            raw_b, peft_b = slot["B"]
            if peft_a != peft_b:
                raise ValueError(
                    f"{st_path}: mixed PEFT/flat naming for layer {lid}.{attr}"
                )
            oriented = _orient_lora_pair(
                raw_a,
                raw_b,
                expected_rank=rank,
                is_peft_weight=peft_a,
                fan_in_fan_out=fan_in_fan_out,
                grouped=(attr == "wo_a"),
                label=f"L{lid}.{attr}",
            )
            setattr(ll, attr, oriented)
            seen_attrs.add(attr)

        grp_indices = sorted(g for l_id, g in wo_a_group_pairs if l_id == lid)
        if grp_indices:
            if ll.wo_a is not None:
                raise ValueError(
                    f"{st_path}: layer {lid} defines both 3D wo_a and per-group wo_a tensors"
                )
            n_groups = (
                int(wo_a_groups_cfg)
                if wo_a_groups_cfg is not None
                else (max(grp_indices) + 1)
            )
            if grp_indices != list(range(n_groups)):
                raise ValueError(
                    f"{st_path}: layer {lid} wo_a groups {grp_indices} must be contiguous 0..{n_groups - 1}"
                )
            a_list, b_list = [], []
            for g in range(n_groups):
                slot = wo_a_group_pairs[(lid, g)]
                if "A" not in slot or "B" not in slot:
                    raise ValueError(
                        f"{st_path}: incomplete wo_a group {g} pair for layer {lid}"
                    )
                raw_a, peft_a = slot["A"]
                raw_b, peft_b = slot["B"]
                if peft_a != peft_b:
                    raise ValueError(
                        f"{st_path}: mixed PEFT/flat naming for layer {lid}.wo_a.g{g}"
                    )
                a_g, b_g = _orient_lora_pair(
                    raw_a,
                    raw_b,
                    expected_rank=rank,
                    is_peft_weight=peft_a,
                    fan_in_fan_out=fan_in_fan_out,
                    grouped=False,
                    label=f"L{lid}.wo_a.g{g}",
                )
                a_list.append(a_g)
                b_list.append(b_g)
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
            seen_attrs.add("wo_a")

        if allowed_attrs is not None:
            for attr in _ALL_ATTRS:
                if getattr(ll, attr) is not None and attr not in allowed_attrs:
                    raise ValueError(
                        f"{adapter_dir}: undeclared LoRA target {attr!r} present in layer {lid}"
                    )

        inferred_hidden = _validate_layer_lora(
            ll,
            hidden_size=inferred_hidden,
            expected_rank=rank,
            label=f"{adapter_dir.name}.L{lid}",
        )
        layers[lid] = ll

    return LoRAAdapterBundle(
        layers=layers,
        lora_rank=rank,
        lora_alpha=lora_alpha,
        lora_scale=lora_scale,
        hidden_size=inferred_hidden,
        target_modules=tuple(sorted(seen_attrs)),
        fan_in_fan_out=fan_in_fan_out,
        adapter_sha256=actual_sha,
        source_path=str(adapter_dir),
    )


def slice_column_range(b: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start < 0 or end < start:
        raise ValueError(f"invalid column range [{start}, {end})")
    if end == start:
        return b.new_zeros((b.shape[0], 0))
    if start >= b.shape[1]:
        return b.new_zeros((b.shape[0], end - start))
    if end > b.shape[1]:
        pad = b.new_zeros((b.shape[0], end - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    return b[:, start:end].contiguous()


def slice_row_range(a: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start < 0 or end < start:
        raise ValueError(f"invalid row range [{start}, {end})")
    if end == start:
        return a.new_zeros((0, a.shape[1]))
    if start >= a.shape[0]:
        return a.new_zeros((end - start, a.shape[1]))
    if end > a.shape[0]:
        pad = a.new_zeros((end - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    return a[start:end, :].contiguous()


def pad_and_slice_column(
    b: torch.Tensor,
    shard_rank: int,
    tp_size: int,
    partition_size: int,
    *,
    partition_stride: int | None = None,
) -> torch.Tensor:
    stride = partition_size if partition_stride is None else int(partition_stride)
    total_padded = tp_size * stride
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds tp_size*stride={total_padded}"
        )
    start = shard_rank * stride
    return slice_column_range(b, start, start + partition_size)


def pad_and_slice_row(
    a: torch.Tensor,
    shard_rank: int,
    tp_size: int,
    partition_size: int,
    *,
    partition_stride: int | None = None,
) -> torch.Tensor:
    stride = partition_size if partition_stride is None else int(partition_stride)
    total_padded = tp_size * stride
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds tp_size*stride={total_padded}"
        )
    start = shard_rank * stride
    return slice_row_range(a, start, start + partition_size)


def _pad_rank_2d(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad LoRA rank up to a multiple of 16 for Tensor Core MMA tiles."""
    r = int(a.shape[1])
    rem = r % 16
    if rem == 0:
        return a, b
    pad = 16 - rem
    a_pad = torch.cat((a, a.new_zeros((a.shape[0], pad))), dim=1)
    b_pad = torch.cat((b, b.new_zeros((pad, b.shape[1]))), dim=0)
    return a_pad, b_pad


def _pad_rank_3d(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad grouped LoRA rank up to a multiple of 16 for Tensor Core MMA tiles."""
    r = int(a.shape[2])
    rem = r % 16
    if rem == 0:
        return a, b
    pad = 16 - rem
    a_pad = torch.cat((a, a.new_zeros((a.shape[0], a.shape[1], pad))), dim=2)
    b_pad = torch.cat((b, b.new_zeros((b.shape[0], pad, b.shape[2]))), dim=1)
    return a_pad, b_pad


def _resolve_layer_mlp(layer: Any) -> Any:
    """Return the ``DeepseekV4MLP`` module of ``layer`` (``shared_experts`` for
    MoE layers, or the dense MLP itself on layer 0 / dense layers)."""
    ffn = getattr(layer, "ffn", None)
    if ffn is None:
        ffn = getattr(layer, "mlp", None)
    if ffn is None:
        return None
    shexp = getattr(ffn, "shared_experts", None)
    if shexp is not None:
        return shexp
    if hasattr(ffn, "gate_up_proj") and hasattr(ffn, "down_proj"):
        return ffn
    return None


class ShardedLayerLoRA:
    """TP-sharded BF16 device-resident LoRA weights with stacked ``wqakv``."""

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        group_start: int,
        group_count: int,
        heads_per_group: int,
        head_dim: int,
        o_lora_rank: int,
        shexp_local_inter: int | None,
        device: torch.device,
        moe_shard_rank: int | None = None,
        shexp_stride: int | None = None,
        shexp_mxfp8: bool = False,
        needs_w2_reduce: bool = False,
        hidden_size: int | None = None,
        q_lora_rank: int | None = None,
        kv_lora_rank: int | None = None,
        sp_full_heads: bool = False,
        sp_wo_rank_groups: tuple[int, ...] = (),
        sp_attn_perm: tuple[int, ...] | None = None,
        padded_groups: int | None = None,
        enable_sp_wq_b_a: bool = True,
    ) -> None:
        self.scale = float(scale)
        self.needs_w2_reduce = bool(needs_w2_reduce)
        self.hidden_size = hidden_size
        self.sp_full_heads = bool(sp_full_heads)
        eff_moe_rank = tp_rank if moe_shard_rank is None else int(moe_shard_rank)

        def mv_a(t: torch.Tensor) -> torch.Tensor:
            return t.to(dtype=torch.bfloat16).clone().contiguous().to(device=device)

        def mv_b(t: torch.Tensor) -> torch.Tensor:
            scaled = t.to(dtype=torch.float32) * float(scale)
            return scaled.to(dtype=torch.bfloat16).clone().contiguous().to(device=device)

        def mv_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ap, bp = _pad_rank_2d(a, b)
            return mv_a(ap), mv_b(bp)

        if q_lora_rank is not None:
            if raw.wq_a is not None and int(raw.wq_a[1].shape[1]) != int(q_lora_rank):
                raise ValueError(
                    f"wq_a LoRA output dim {raw.wq_a[1].shape[1]} != q_lora_rank {q_lora_rank}"
                )
            if raw.wq_b is not None and int(raw.wq_b[0].shape[0]) != int(q_lora_rank):
                raise ValueError(
                    f"wq_b LoRA input dim {raw.wq_b[0].shape[0]} != q_lora_rank {q_lora_rank}"
                )
        if kv_lora_rank is not None and raw.wkv is not None:
            if int(raw.wkv[1].shape[1]) != int(kv_lora_rank):
                raise ValueError(
                    f"wkv LoRA output dim {raw.wkv[1].shape[1]} != kv_lora_rank {kv_lora_rank}"
                )
        if hidden_size is not None:
            for site in ("wq_a", "wkv", "w1", "w3"):
                p = getattr(raw, site)
                if p is not None and int(p[0].shape[0]) != int(hidden_size):
                    raise ValueError(
                        f"{site} LoRA input dim {p[0].shape[0]} != hidden_size {hidden_size}"
                    )
            for site in ("wo_b", "w2"):
                p = getattr(raw, site)
                if p is not None and int(p[1].shape[1]) != int(hidden_size):
                    raise ValueError(
                        f"{site} LoRA output dim {p[1].shape[1]} != hidden_size {hidden_size}"
                    )

        # wq_a and wkv are replicated across TP.
        self.wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
        self.wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.wq_a is not None and raw.wkv is not None:
            aq, bq = raw.wq_a
            ak, bk = raw.wkv
            rq, nq = bq.shape
            rk, nk = bk.shape
            a_cat_raw = torch.cat((aq, ak), dim=1)
            b_blk_raw = torch.zeros((rq + rk, nq + nk), dtype=torch.float32)
            b_blk_raw[:rq, :nq] = bq.to(torch.float32)
            b_blk_raw[rq:, nq:] = bk.to(torch.float32)
            self.wqakv: tuple[torch.Tensor, torch.Tensor] | None = mv_pair(
                a_cat_raw, b_blk_raw
            )
        else:
            self.wqakv = None
            if raw.wq_a is not None:
                self.wq_a = mv_pair(raw.wq_a[0], raw.wq_a[1])
            if raw.wkv is not None:
                self.wkv = mv_pair(raw.wkv[0], raw.wkv[1])

        g0 = int(group_start)
        g1 = g0 + int(group_count)

        # Validate SP placement metadata upfront before binding any SP weights.
        sp_groups_norm = tuple(int(g) for g in sp_wo_rank_groups)
        sp_perm_norm: tuple[int, ...] = ()
        if sp_groups_norm:
            if len(sp_groups_norm) != tp_size:
                raise ValueError(
                    f"sp_wo_rank_groups length {len(sp_groups_norm)} != tp_size {tp_size}"
                )
            if any(g < 0 for g in sp_groups_norm):
                raise ValueError(
                    f"sp_wo_rank_groups must be non-negative, got {sp_groups_norm}"
                )
            if sp_groups_norm[tp_rank] != int(group_count):
                raise ValueError(
                    f"sp_wo_rank_groups[{tp_rank}]={sp_groups_norm[tp_rank]} != "
                    f"local group_count {group_count}"
                )
            sp_perm_norm = (
                tuple(int(p) for p in sp_attn_perm)
                if sp_attn_perm is not None
                else tuple(range(tp_size))
            )
            if len(sp_perm_norm) != tp_size or set(sp_perm_norm) != set(range(tp_size)):
                raise ValueError(
                    f"sp_attn_perm must be a bijection of range({tp_size}), "
                    f"got {sp_perm_norm}"
                )
        if sp_full_heads:
            if (
                not sp_groups_norm
                or len(set(sp_groups_norm)) != 1
                or sp_groups_norm[0] <= 0
            ):
                raise ValueError(
                    f"sp_full_heads requires uniform positive sp_wo_rank_groups, "
                    f"got {sp_groups_norm}"
                )
            total_sp_groups = sum(sp_groups_norm)
            expected_full_q = total_sp_groups * int(heads_per_group) * int(head_dim)
            expected_full_wo = total_sp_groups * int(o_lora_rank)
            if raw.wq_b is not None and int(raw.wq_b[1].shape[1]) != expected_full_q:
                raise ValueError(
                    f"wq_b LoRA full-head output dim {raw.wq_b[1].shape[1]} != "
                    f"expected {expected_full_q} ({total_sp_groups} groups)"
                )
            if raw.wo_b is not None and int(raw.wo_b[0].shape[0]) != expected_full_wo:
                raise ValueError(
                    f"wo_b LoRA full-head input dim {raw.wo_b[0].shape[0]} != "
                    f"expected {expected_full_wo} ({total_sp_groups} groups)"
                )

        if raw.wq_b is not None and group_count > 0:
            q0 = g0 * heads_per_group * head_dim
            q1 = g1 * heads_per_group * head_dim
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = mv_pair(
                raw.wq_b[0],
                slice_column_range(raw.wq_b[1], q0, q1),
            )
        else:
            self.wq_b = None

        # Replicated wq_b A matrix used by Path B sharded-head SP on every TP
        # rank (including 0-head ranks, TP2 expert-offload, and L20-39 non-CED
        # SP layers where sp_wo_rank_groups is empty), shared with self.wq_b[0]
        # and self.wq_b_full[0] with zero duplication.
        self.wq_b_a: torch.Tensor | None = None
        if (
            enable_sp_wq_b_a
            and raw.wq_b is not None
            and tp_size > 1
            and raw.wo_a is None
        ):
            if self.wq_b is not None:
                self.wq_b_a = self.wq_b[0]
            else:
                ap_q, _ = _pad_rank_2d(raw.wq_b[0], raw.wq_b[1])
                self.wq_b_a = mv_a(ap_q)

        if raw.wo_a is not None and group_count > 0:
            a_g, b_g = raw.wo_a
            expected_group_in = heads_per_group * head_dim
            if int(a_g.shape[1]) != expected_group_in:
                raise ValueError(
                    f"wo_a LoRA group input dim {a_g.shape[1]} != {expected_group_in}"
                )
            if int(b_g.shape[2]) != o_lora_rank:
                raise ValueError(
                    f"wo_a LoRA group output dim {b_g.shape[2]} != o_lora_rank {o_lora_rank}"
                )
            if g1 > a_g.shape[0]:
                pad_g = g1 - a_g.shape[0]
                a_g = torch.cat(
                    (a_g, a_g.new_zeros((pad_g, a_g.shape[1], a_g.shape[2]))), dim=0
                )
                b_g = torch.cat(
                    (b_g, b_g.new_zeros((pad_g, b_g.shape[1], b_g.shape[2]))), dim=0
                )
            ap_g, bp_g = _pad_rank_3d(a_g[g0:g1], b_g[g0:g1])
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(ap_g),
                mv_b(bp_g),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None and group_count > 0:
            o0 = g0 * o_lora_rank
            o1 = g1 * o_lora_rank
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = mv_pair(
                slice_row_range(raw.wo_b[0], o0, o1),
                raw.wo_b[1],
            )
        else:
            self.wo_b = None

        # SP prefill attention LoRA weights:
        # - wq_b_full: full-head unsharded wq_b (shares replicated A with wq_b_a)
        # - wo_b_sp_shards: per-peer wo_b shards (shares replicated B across peers)
        #   used by BOTH full-head SP (bit-exact per-shard BF16 rounding before
        #   rank-order sum) and sharded-head SP (_project_sp_shard).
        self.wq_b_full: tuple[torch.Tensor, torch.Tensor] | None = None
        self.wo_b_sp_shards: (
            tuple[tuple[torch.Tensor, torch.Tensor] | None, ...] | None
        ) = None
        if sp_full_heads and raw.wo_a is None and raw.wq_b is not None:
            ap_qf, bp_qf = _pad_rank_2d(raw.wq_b[0], raw.wq_b[1])
            a_shared = self.wq_b_a if self.wq_b_a is not None else mv_a(ap_qf)
            self.wq_b_full = (a_shared, mv_b(bp_qf))
        if sp_groups_norm and raw.wo_a is None and raw.wo_b is not None:
            p_stride = (
                int(padded_groups)
                if padded_groups is not None
                else max(sp_groups_norm)
            )
            if p_stride < max(sp_groups_norm):
                raise ValueError(
                    f"padded_groups {p_stride} < max(sp_wo_rank_groups) {max(sp_groups_norm)}"
                )
            b_shared = self.wo_b[1] if self.wo_b is not None else None
            shards: list[tuple[torch.Tensor, torch.Tensor] | None] = []
            for peer, peer_groups in enumerate(sp_groups_norm):
                if peer_groups <= 0:
                    shards.append(None)
                elif peer == tp_rank and self.wo_b is not None:
                    shards.append(self.wo_b)
                else:
                    p_g0 = sp_perm_norm[peer] * p_stride
                    p_g1 = p_g0 + peer_groups
                    p_o0 = p_g0 * o_lora_rank
                    p_o1 = p_g1 * o_lora_rank
                    a_slice = slice_row_range(raw.wo_b[0], p_o0, p_o1)
                    if b_shared is not None:
                        ap, _ = _pad_rank_2d(a_slice, raw.wo_b[1])
                        shards.append((mv_a(ap), b_shared))
                    else:
                        ap, bp = _pad_rank_2d(a_slice, raw.wo_b[1])
                        b_shared = mv_b(bp)
                        shards.append((mv_a(ap), b_shared))
            self.wo_b_sp_shards = tuple(shards)

        self.w1: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w3: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w2: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA has MLP/shared_experts weights, but no MLP module is present."
            )
        if shexp_local_inter is not None and shexp_local_inter > 0:
            stride = shexp_local_inter if shexp_stride is None else int(shexp_stride)
            if raw.w1 is not None:
                self.w1 = mv_pair(
                    raw.w1[0],
                    pad_and_slice_column(
                        raw.w1[1],
                        eff_moe_rank,
                        tp_size,
                        shexp_local_inter,
                        partition_stride=stride,
                    ),
                )
            if raw.w3 is not None:
                self.w3 = mv_pair(
                    raw.w3[0],
                    pad_and_slice_column(
                        raw.w3[1],
                        eff_moe_rank,
                        tp_size,
                        shexp_local_inter,
                        partition_stride=stride,
                    ),
                )
            if raw.w2 is not None:
                self.w2 = mv_pair(
                    pad_and_slice_row(
                        raw.w2[0],
                        eff_moe_rank,
                        tp_size,
                        shexp_local_inter,
                        partition_stride=stride,
                    ),
                    raw.w2[1],
                )
        self.shexp_w2 = self.w2
        self.shexp_mxfp8 = shexp_mxfp8

    @property
    def has_wqa_wkv_lora(self) -> bool:
        return (
            self.wqakv is not None
            or self.wq_a is not None
            or self.wkv is not None
        )

    @property
    def has_local_wo_lora(self) -> bool:
        return self.wo_a is not None or self.wo_b is not None

    @property
    def has_sp_wo_b_lora(self) -> bool:
        return self.wo_a is None and self.wo_b_sp_shards is not None

    @classmethod
    def from_layer_modules(
        cls,
        raw: LayerLoRA,
        *,
        scale: float,
        attn: Any,
        ffn: Any,
        tp_rank: int,
        tp_size: int,
        device: torch.device,
        enable_sp_weights: bool = True,
    ) -> ShardedLayerLoRA:
        attn_shard_rank = int(getattr(attn, "_attn_shard_rank", tp_rank))
        group_count = int(getattr(attn, "n_local_groups", 0))
        n_groups_total = int(
            getattr(attn, "n_groups", group_count * max(1, tp_size))
        )
        padded_groups = int(
            getattr(
                attn,
                "_padded_local_groups",
                n_groups_total // tp_size if tp_size > 0 else group_count,
            )
        )
        group_start = attn_shard_rank * padded_groups
        heads_per_group = int(
            getattr(
                attn,
                "_heads_per_group",
                attn.n_local_heads // group_count if group_count > 0 else 8,
            )
        )

        moe_shard_rank = int(getattr(ffn, "_moe_shard_rank", tp_rank))
        shexp = getattr(ffn, "shared_experts", None)
        if shexp is None and ffn is not None and hasattr(ffn, "gate_up_proj") and hasattr(ffn, "down_proj"):
            shexp = ffn
        shexp_local_inter: int | None = None
        shexp_stride: int | None = None
        down = getattr(shexp, "down_proj", None)
        activation = getattr(shexp, "act_fn", None)
        if shexp is not None:
            gu = getattr(shexp, "gate_up_proj", None)
            if down is not None and hasattr(down, "input_size_per_partition"):
                shexp_local_inter = int(down.input_size_per_partition)
            elif gu is not None and hasattr(gu, "output_size_per_partition"):
                shexp_local_inter = int(gu.output_size_per_partition) // 2
            n_shared = int(getattr(ffn, "n_shared_experts", 1) or 1)
            if hasattr(ffn, "padded_intermediate_per_rank"):
                shexp_stride = int(ffn.padded_intermediate_per_rank) * n_shared
            elif hasattr(shexp, "_padded_intermediate_per_rank"):
                shexp_stride = int(shexp._padded_intermediate_per_rank)
            else:
                shexp_stride = shexp_local_inter

        needs_w2_reduce = bool(
            raw.w2 is not None
            and down is not None
            and getattr(down, "reduce_results", False)
            and getattr(down, "tp_size", tp_size) > 1
        )
        hidden_size = getattr(attn, "hidden_size", None)
        q_lora_rank = getattr(attn, "q_lora_rank", None)
        kv_lora_rank = getattr(attn, "kv_lora_rank", 512)

        sp_wo_rank_groups: tuple[int, ...] = ()
        sp_full_heads = False
        sp_attn_perm: tuple[int, ...] | None = None
        if enable_sp_weights and raw.wo_a is None and tp_size > 1:
            layout_fn = getattr(attn, "_sp_lora_layout", None)
            if callable(layout_fn):
                layout = layout_fn()
                sp_wo_rank_groups = tuple(int(g) for g in layout.rank_groups)
                sp_full_heads = bool(layout.full_heads)
                if layout.attn_perm:
                    sp_attn_perm = tuple(int(p) for p in layout.attn_perm)
                if layout.padded_groups > 0:
                    padded_groups = int(layout.padded_groups)
            else:
                wo_proj = getattr(attn, "_wo_projection_weights", None)
                if wo_proj is not None and getattr(wo_proj, "sp_rank_groups", ()):
                    sp_wo_rank_groups = tuple(int(g) for g in wo_proj.sp_rank_groups)
                    sp_full_heads = bool(getattr(wo_proj, "sp_full_heads", False))
                else:
                    rank_groups_fn = getattr(attn, "_sp_wo_rank_groups", None)
                    if callable(rank_groups_fn):
                        sp_wo_rank_groups = tuple(int(g) for g in rank_groups_fn())
                    full_heads_fn = getattr(attn, "_sp_full_heads_count", None)
                    if callable(full_heads_fn):
                        sp_full_heads = int(full_heads_fn()) > 0
                if sp_wo_rank_groups:
                    if hasattr(attn, "_attn_shard_rank"):
                        hf = getattr(
                            getattr(
                                getattr(attn, "config", None), "model_config", None
                            ),
                            "hf_config",
                            None,
                        )
                        if hf is not None:
                            from spark_ds41.model.placement import (
                                attention_layer_permutation,
                            )

                            sp_attn_perm = attention_layer_permutation(
                                hf, int(getattr(attn, "layer_id", -1)), tp_size
                            )
                    if sp_attn_perm is None:
                        sp_attn_perm = tuple(range(tp_size))

        return cls(
            raw,
            scale=scale,
            tp_rank=tp_rank,
            tp_size=tp_size,
            group_start=group_start,
            group_count=group_count,
            heads_per_group=heads_per_group,
            head_dim=int(attn.head_dim),
            o_lora_rank=int(attn.o_lora_rank),
            shexp_local_inter=shexp_local_inter,
            device=device,
            moe_shard_rank=moe_shard_rank,
            shexp_stride=shexp_stride,
            shexp_mxfp8=bool(
                getattr(activation, "forward_mxfp8", None) is not None
                and getattr(down, "tilelang_mxfp8_input", False)
                and shexp_local_inter is not None
                and shexp_local_inter >= 32
                and shexp_local_inter % 32 == 0
            ),
            needs_w2_reduce=needs_w2_reduce,
            hidden_size=None if hidden_size is None else int(hidden_size),
            q_lora_rank=None if q_lora_rank is None else int(q_lora_rank),
            kv_lora_rank=None if kv_lora_rank is None else int(kv_lora_rank),
            sp_full_heads=sp_full_heads,
            sp_wo_rank_groups=sp_wo_rank_groups,
            sp_attn_perm=sp_attn_perm,
            padded_groups=padded_groups,
            enable_sp_wq_b_a=enable_sp_weights,
        )

    def collect_kernel_shapes(
        self,
        bf16_shapes: set[tuple[int, int, int]],
        mxfp8_shapes: set[tuple[int, int, int]],
        row_select_widths: set[int] | None = None,
        bf16_down_shapes: set[tuple[int, int]] | None = None,
        up_only_shapes: set[tuple[int, int]] | None = None,
    ) -> None:
        if self.wqakv is not None:
            a, b = self.wqakv
            bf16_shapes.add((int(a.shape[0]), int(a.shape[1]), int(b.shape[1])))
        else:
            for p in (self.wq_a, self.wkv):
                if p is not None:
                    bf16_shapes.add(
                        (int(p[0].shape[0]), int(p[0].shape[1]), int(p[1].shape[1]))
                    )
        if self.wq_b is not None:
            q_shape = (
                int(self.wq_b[0].shape[0]),
                int(self.wq_b[0].shape[1]),
                int(self.wq_b[1].shape[1]),
            )
            bf16_shapes.add(q_shape)
            if self.wq_b_a is not None and up_only_shapes is not None:
                up_only_shapes.add((int(self.wq_b[1].shape[0]), int(self.wq_b[1].shape[1])))
        if self.wq_b_a is not None and bf16_down_shapes is not None:
            bf16_down_shapes.add((int(self.wq_b_a.shape[0]), int(self.wq_b_a.shape[1])))
        if self.wq_b_full is not None:
            bf16_shapes.add(
                (
                    int(self.wq_b_full[0].shape[0]),
                    int(self.wq_b_full[0].shape[1]),
                    int(self.wq_b_full[1].shape[1]),
                )
            )
        if self.wo_a is not None:
            ag, bg = self.wo_a
            if ag.shape[0] > 0:
                bf16_shapes.add((int(ag.shape[1]), int(ag.shape[2]), int(bg.shape[2])))
            if self.wo_b is not None:
                bf16_shapes.add(
                    (
                        int(self.wo_b[0].shape[0]),
                        int(self.wo_b[0].shape[1]),
                        int(self.wo_b[1].shape[1]),
                    )
                )
        elif self.wo_b is not None:
            mxfp8_shapes.add(
                (
                    int(self.wo_b[0].shape[0]),
                    int(self.wo_b[0].shape[1]),
                    int(self.wo_b[1].shape[1]),
                )
            )
        if self.wo_b_sp_shards is not None:
            for shard in self.wo_b_sp_shards:
                if shard is not None:
                    mxfp8_shapes.add(
                        (
                            int(shard[0].shape[0]),
                            int(shard[0].shape[1]),
                            int(shard[1].shape[1]),
                        )
                    )

        for p in (self.w1, self.w3):
            if p is not None:
                bf16_shapes.add(
                    (int(p[0].shape[0]), int(p[0].shape[1]), int(p[1].shape[1]))
                )
        if self.w2 is not None:
            shapes = mxfp8_shapes if self.shexp_mxfp8 else bf16_shapes
            a, b = self.w2
            shapes.add((int(a.shape[0]), int(a.shape[1]), int(b.shape[1])))

        if (
            row_select_widths is not None
            and self.w2 is not None
            and self.needs_w2_reduce
        ):
            row_select_widths.add(int(self.w2[1].shape[1]))


class LoRARuntime(nn.Module):
    """Per-rank LoRA weights, persistent row-mark buffer, and per-step active state."""

    def __init__(
        self,
        cfg: LoRAConfig,
        bundle: LoRAAdapterBundle,
        max_tokens: int = 16384,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.bundle = bundle
        self.adapted_layers: frozenset[int] = frozenset(bundle.layers.keys())
        self.first_adapted_layer: int | None = (
            min(self.adapted_layers) if self.adapted_layers else None
        )
        self.first_non_sp_layer: int | None = min(
            (lid for lid, ll in bundle.layers.items() if not ll.supports_sp_prefill()),
            default=None,
        )
        self.adapter_signature: tuple[Any, ...] = (
            tuple(
                (lid, tuple(ll.target_names()))
                for lid, ll in sorted(bundle.layers.items())
            ),
            bundle.lora_rank,
            float(bundle.lora_alpha),
            float(bundle.lora_scale),
            bundle.hidden_size,
            bool(bundle.fan_in_fan_out),
            bundle.adapter_sha256,
        )
        self.max_tokens = max(1, int(max_tokens))
        self.register_buffer(
            "rows",
            torch.zeros(self.max_tokens, dtype=torch.int32),
            persistent=False,
        )
        self.step_active: bool = False
        self.capture_enabled: bool | None = None
        self.sharded_layers: dict[int, ShardedLayerLoRA] = {}
        self.weights_bound: bool = False
        self._active_rows: torch.Tensor | None = None
        self.max_kernel_rank: int = max(16, ((bundle.lora_rank + 15) // 16) * 16)
        self.max_kernel_split_k: int = 8

    def has_local_layers(self, start_layer: int, end_layer: int) -> bool:
        return any(start_layer <= lid < end_layer for lid in self.adapted_layers)

    def iter_layer_bundles(self):
        return self.bundle.layers.items()

    def set_step_active_rows(
        self,
        full_num_tokens: int,
        ced_indices: torch.Tensor | None,
        *,
        decoder_compacted: bool = False,
        gather_fn: Any = None,
    ) -> torch.Tensor:
        full_rows = self.step_rows(full_num_tokens)
        self._active_rows = (
            gather_fn(full_rows, ced_indices)
            if decoder_compacted and ced_indices is not None and gather_fn is not None
            else full_rows
        )
        return full_rows

    def compact_active_rows(
        self,
        full_snapshot: Any,
        boundary_indices: torch.Tensor,
        *,
        gather_fn: Any,
    ) -> None:
        if full_snapshot is not None:
            self._active_rows = gather_fn(full_snapshot, boundary_indices)

    def clear_active_rows(self) -> None:
        self._active_rows = None

    def clone_paused_rows(self, full_snapshot: Any) -> torch.Tensor | None:
        if full_snapshot is None:
            return None
        return full_snapshot.clone()

    def restore_paused_rows(
        self,
        saved_snapshot: Any,
        full_num_tokens: int,
        ced_indices: torch.Tensor | None,
        *,
        decoder_compacted: bool = False,
        gather_fn: Any = None,
    ) -> torch.Tensor:
        self.step_active = True
        full_rows = (
            saved_snapshot
            if saved_snapshot is not None
            else self.step_rows(full_num_tokens)
        )
        self._active_rows = (
            gather_fn(full_rows, ced_indices)
            if decoder_compacted and ced_indices is not None and gather_fn is not None
            else full_rows
        )
        return full_rows

    def current_rows(self, num_tokens: int) -> torch.Tensor:
        active = self._active_rows
        if active is not None:
            if num_tokens > active.shape[0]:
                raise ValueError(
                    f"LoRARuntime active_rows holds {active.shape[0]} rows, got {num_tokens}"
                )
            return active[:num_tokens]
        return self.step_rows(num_tokens)

    def step_rows(self, num_tokens: int) -> torch.Tensor:
        if num_tokens > self.rows.shape[0]:
            raise ValueError(
                f"LoRARuntime marks at most {self.rows.shape[0]} rows, got {num_tokens}"
            )
        return self.rows[:num_tokens]

    def local_rows(self, sp_rows: Any) -> torch.Tensor | None:
        """Return this rank's slice of active row marks for ``sp_rows``, or None if empty."""
        if sp_rows.real_rows <= 0:
            return None
        return self.current_rows(sp_rows.num_tokens)[
            sp_rows.start : sp_rows.start + sp_rows.real_rows
        ]

    def bind_to_model(self, model: Any, tp_rank: int, tp_size: int) -> str:
        if self.weights_bound:
            return ""
        bundle = self.bundle
        # Keep only lightweight metadata after GPU shards are materialized.
        metadata = replace(bundle, layers={})
        local_lids = sorted(
            lid
            for lid in bundle.layers
            if model.start_layer <= lid < model.end_layer
        )
        self.sharded_layers.clear()
        if not local_lids:
            self.bundle = metadata
            self.weights_bound = True
            return ""

        sample_layer = model.layers[local_lids[0]]
        param = next(sample_layer.parameters(), None)
        device = param.device if param is not None else torch.device("cpu")
        if self.rows.is_meta or self.rows.device != device:
            self.register_buffer(
                "rows",
                torch.zeros(self.max_tokens, dtype=torch.int32, device=device),
                persistent=False,
            )

        ced_start = getattr(model, "ced_decoder_start", None)
        model_can_sp = bool(getattr(model, "prefill_sp_min_rows", 1)) and (
            self.first_non_sp_layer is None
            or (ced_start is not None and int(ced_start) <= self.first_non_sp_layer)
        )
        for lid in local_lids:
            raw = bundle.layers[lid]
            layer = model.layers[lid]
            attn = getattr(layer, "attn", None)
            if attn is None:
                continue
            ffn = getattr(layer, "ffn", None)
            if ffn is None:
                ffn = getattr(layer, "mlp", None)
            enable_sp_weights = model_can_sp and (
                self.first_non_sp_layer is None or lid < self.first_non_sp_layer
            )
            sharded = ShardedLayerLoRA.from_layer_modules(
                raw,
                scale=bundle.lora_scale,
                attn=attn,
                ffn=ffn,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=device,
                enable_sp_weights=enable_sp_weights,
            )
            self.sharded_layers[lid] = sharded
            if raw.has_attn_lora():
                existing = tuple(getattr(attn, "_dsv41_loras", ()))
                updated = (*existing, (sharded, self))
                attn._dsv41_loras = updated
                attn._dsv41_lora_active = True
                if len(updated) == 1:
                    attn._dsv41_lora = sharded
                    attn._dsv41_lora_runtime = self
                else:
                    attn._dsv41_lora = None
                    attn._dsv41_lora_runtime = None
                wo_proj = getattr(attn, "_wo_projection_weights", None)
                if (
                    wo_proj is not None
                    and sharded.sp_full_heads
                    and sharded.has_sp_wo_b_lora
                ):
                    wo_proj._needs_sp_full_b_shards = True
            mlp = _resolve_layer_mlp(layer)
            if mlp is not None and raw.has_mlp_lora():
                existing_mlp = tuple(getattr(mlp, "_dsv41_loras", ()))
                updated_mlp = (*existing_mlp, (sharded, self))
                mlp._dsv41_loras = updated_mlp
                mlp._dsv41_lora_active = True
                if len(updated_mlp) == 1:
                    mlp._dsv41_lora = sharded
                    mlp._dsv41_lora_runtime = self
                else:
                    mlp._dsv41_lora = None
                    mlp._dsv41_lora_runtime = None

        bf16_shapes, mxfp8_shapes, _, bf16_down_shapes, _ = self._collect_shapes()
        max_r = 0
        max_sk = 1
        for k, r_total, _ in bf16_shapes:
            max_r = max(max_r, r_total)
            max_sk = max(max_sk, tilelang_lora.select_split_k(k, r_total, mxfp8=False))
        for k, r_total in bf16_down_shapes:
            max_r = max(max_r, r_total)
            max_sk = max(max_sk, tilelang_lora.select_split_k(k, r_total, mxfp8=False))
        for k, r_total, _ in mxfp8_shapes:
            max_r = max(max_r, r_total)
            max_sk = max(max_sk, tilelang_lora.select_split_k(k, r_total, mxfp8=True))
        if max_r > 0:
            self.max_kernel_rank = max_r
            self.max_kernel_split_k = max_sk

        self.bundle = metadata
        self.weights_bound = True
        return (
            f"spark_ds41 lora bound on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(model={self.cfg.lora_model!r} rank={bundle.lora_rank} "
            f"scale={bundle.lora_scale:.4f} local_layers={len(self.sharded_layers)} "
            f"targets={list(bundle.target_modules)})"
        )

    def _collect_shapes(
        self,
    ) -> tuple[
        set[tuple[int, int, int]],
        set[tuple[int, int, int]],
        set[int],
        set[tuple[int, int]],
        set[tuple[int, int]],
    ]:
        bf16_shapes: set[tuple[int, int, int]] = set()
        mxfp8_shapes: set[tuple[int, int, int]] = set()
        row_select_widths: set[int] = set()
        bf16_down_shapes: set[tuple[int, int]] = set()
        up_only_shapes: set[tuple[int, int]] = set()
        for sharded in self.sharded_layers.values():
            sharded.collect_kernel_shapes(
                bf16_shapes,
                mxfp8_shapes,
                row_select_widths,
                bf16_down_shapes,
                up_only_shapes,
            )
        return (
            bf16_shapes,
            mxfp8_shapes,
            row_select_widths,
            bf16_down_shapes,
            up_only_shapes,
        )

    def reserve_profile_scratch(self, max_num_tokens: int | None = None) -> int:
        if not self.sharded_layers:
            return 0
        tokens = int(max_num_tokens) if max_num_tokens is not None else self.max_tokens
        dev = self.rows.device if self.rows.is_cuda else None
        return tilelang_lora.reserve_lora_workspace(
            tokens,
            max_rank=self.max_kernel_rank,
            max_split_k=self.max_kernel_split_k,
            device=dev,
        )

    def declare_kernels(self) -> None:
        if not self.sharded_layers:
            return
        (
            bf16_shapes,
            mxfp8_shapes,
            row_select_widths,
            bf16_down_shapes,
            up_only_shapes,
        ) = self._collect_shapes()
        tilelang_lora.declare_lora_kernels(
            bf16_lora_shapes=bf16_shapes,
            mxfp8_lora_shapes=mxfp8_shapes,
            row_select_widths=row_select_widths,
            bf16_down_shapes=bf16_down_shapes,
            up_only_shapes=up_only_shapes,
        )


class MultiLoRARuntime(nn.Module):
    """Coordinates multiple co-served ``LoRARuntime`` adapters in one engine."""

    def __init__(self, adapters: list[LoRARuntime] | tuple[LoRARuntime, ...]) -> None:
        super().__init__()
        if len(adapters) < 2:
            raise ValueError("MultiLoRARuntime requires at least two adapters")
        self.adapters = nn.ModuleList(adapters)
        self.by_model: dict[str, LoRARuntime] = {}
        for adapter in adapters:
            name = adapter.cfg.lora_model
            if name in self.by_model:
                raise ValueError(f"Duplicate LoRA model name {name!r}")
            self.by_model[name] = adapter
        self.cfg = adapters[0].cfg
        self.adapted_layers: frozenset[int] = frozenset().union(
            *(a.adapted_layers for a in adapters)
        )
        self.adapter_signature: tuple[Any, ...] = tuple(
            (a.cfg.lora_model, a.adapter_signature) for a in adapters
        )
        self.max_tokens = max(a.max_tokens for a in adapters)
        self.weights_bound: bool = False
        self.max_kernel_rank: int = max(a.max_kernel_rank for a in adapters)
        self.max_kernel_split_k: int = max(a.max_kernel_split_k for a in adapters)

    @property
    def step_active(self) -> bool:
        return any(a.step_active for a in self.adapters)

    @property
    def first_adapted_layer(self) -> int | None:
        active = [a for a in self.adapters if a.step_active]
        pool = active if active else list(self.adapters)
        return min(
            (a.first_adapted_layer for a in pool if a.first_adapted_layer is not None),
            default=None,
        )

    @property
    def first_non_sp_layer(self) -> int | None:
        active = [a for a in self.adapters if a.step_active]
        pool = active if active else list(self.adapters)
        return min(
            (a.first_non_sp_layer for a in pool if a.first_non_sp_layer is not None),
            default=None,
        )

    def has_local_layers(self, start_layer: int, end_layer: int) -> bool:
        return any(a.has_local_layers(start_layer, end_layer) for a in self.adapters)

    def iter_layer_bundles(self):
        for adapter in self.adapters:
            yield from adapter.bundle.layers.items()

    def set_step_active_rows(
        self,
        full_num_tokens: int,
        ced_indices: torch.Tensor | None,
        *,
        decoder_compacted: bool = False,
        gather_fn: Any = None,
    ) -> tuple[tuple[int, torch.Tensor], ...]:
        snapshots: list[tuple[int, torch.Tensor]] = []
        for idx, adapter in enumerate(self.adapters):
            if adapter.step_active:
                full_rows = adapter.set_step_active_rows(
                    full_num_tokens,
                    ced_indices,
                    decoder_compacted=decoder_compacted,
                    gather_fn=gather_fn,
                )
                snapshots.append((idx, full_rows))
            else:
                adapter.clear_active_rows()
        return tuple(snapshots)

    def compact_active_rows(
        self,
        full_snapshot: Any,
        boundary_indices: torch.Tensor,
        *,
        gather_fn: Any,
    ) -> None:
        if not full_snapshot:
            return
        for idx, full_rows in full_snapshot:
            self.adapters[idx].compact_active_rows(
                full_rows, boundary_indices, gather_fn=gather_fn
            )

    def clear_active_rows(self) -> None:
        for adapter in self.adapters:
            adapter.clear_active_rows()

    def clone_paused_rows(
        self, full_snapshot: Any
    ) -> tuple[tuple[int, torch.Tensor], ...] | None:
        if not full_snapshot:
            return None
        return tuple((idx, rows.clone()) for idx, rows in full_snapshot)

    def restore_paused_rows(
        self,
        saved_snapshot: Any,
        full_num_tokens: int,
        ced_indices: torch.Tensor | None,
        *,
        decoder_compacted: bool = False,
        gather_fn: Any = None,
    ) -> tuple[tuple[int, torch.Tensor], ...]:
        saved_map = dict(saved_snapshot or ())
        snapshots: list[tuple[int, torch.Tensor]] = []
        for idx, adapter in enumerate(self.adapters):
            if idx in saved_map:
                full_rows = adapter.restore_paused_rows(
                    saved_map[idx],
                    full_num_tokens,
                    ced_indices,
                    decoder_compacted=decoder_compacted,
                    gather_fn=gather_fn,
                )
                snapshots.append((idx, full_rows))
            else:
                adapter.step_active = False
                adapter.clear_active_rows()
        return tuple(snapshots)

    def bind_to_model(self, model: Any, tp_rank: int, tp_size: int) -> str:
        if self.weights_bound:
            return ""
        msgs: list[str] = []
        for adapter in self.adapters:
            msg = adapter.bind_to_model(model, tp_rank, tp_size)
            if msg:
                msgs.append(msg)
        self.max_kernel_rank = max(
            (a.max_kernel_rank for a in self.adapters), default=16
        )
        self.max_kernel_split_k = max(
            (a.max_kernel_split_k for a in self.adapters), default=8
        )
        self.weights_bound = True
        return "\n".join(msgs)

    def reserve_profile_scratch(self, max_num_tokens: int | None = None) -> int:
        if not any(a.sharded_layers for a in self.adapters):
            return 0
        tokens = int(max_num_tokens) if max_num_tokens is not None else self.max_tokens
        dev = next(
            (a.rows.device for a in self.adapters if a.rows.is_cuda),
            None,
        )
        return tilelang_lora.reserve_lora_workspace(
            tokens,
            max_rank=self.max_kernel_rank,
            max_split_k=self.max_kernel_split_k,
            device=dev,
        )

    def declare_kernels(self) -> None:
        bf16_shapes: set[tuple[int, int, int]] = set()
        mxfp8_shapes: set[tuple[int, int, int]] = set()
        row_select_widths: set[int] = set()
        bf16_down_shapes: set[tuple[int, int]] = set()
        up_only_shapes: set[tuple[int, int]] = set()
        for adapter in self.adapters:
            if not adapter.sharded_layers:
                continue
            b, m, r, d, u = adapter._collect_shapes()
            bf16_shapes |= b
            mxfp8_shapes |= m
            row_select_widths |= r
            bf16_down_shapes |= d
            up_only_shapes |= u
        if not (
            bf16_shapes
            or mxfp8_shapes
            or row_select_widths
            or bf16_down_shapes
            or up_only_shapes
        ):
            return
        tilelang_lora.declare_lora_kernels(
            bf16_lora_shapes=bf16_shapes,
            mxfp8_lora_shapes=mxfp8_shapes,
            row_select_widths=row_select_widths,
            bf16_down_shapes=bf16_down_shapes,
            up_only_shapes=up_only_shapes,
        )


def create_lora_runtime(
    num_layers: int,
    hidden_size: int,
    max_tokens: int = 16384,
    *,
    logger: Any = None,
) -> LoRARuntime | MultiLoRARuntime | None:
    """Create ``LoRARuntime`` or ``MultiLoRARuntime`` from environment, or ``None``."""
    cfgs = LoRAConfig.from_env_all()
    if not cfgs:
        return None
    runtimes: list[LoRARuntime] = []
    for cfg in cfgs:
        bundle = load_lora_bundle(
            cfg.lora_dir,
            expected_hidden_size=hidden_size,
            num_layers=num_layers,
        )
        if bundle.hidden_size is not None and bundle.hidden_size != hidden_size:
            raise ValueError(
                f"LoRA adapter hidden_size={bundle.hidden_size} != model hidden_size={hidden_size}"
            )
        rt = LoRARuntime(cfg, bundle, max_tokens=max_tokens)
        if logger is not None:
            logger.info(
                "spark_ds41 lora enabled: dir=%s model=%r rank=%d alpha=%.3f scale=%.4f "
                "layers=%d targets=%s",
                cfg.lora_dir,
                cfg.lora_model,
                bundle.lora_rank,
                bundle.lora_alpha,
                bundle.lora_scale,
                len(bundle.layers),
                list(bundle.target_modules),
            )
        runtimes.append(rt)
    if len(runtimes) == 1:
        return runtimes[0]
    return MultiLoRARuntime(runtimes)


def lora_tp_signature(
    runtime: LoRARuntime | MultiLoRARuntime | None,
) -> tuple[Any, ...]:
    if runtime is None:
        return ("inert",)
    if isinstance(runtime, MultiLoRARuntime):
        return ("active_multi", runtime.adapter_signature)
    return (
        "active",
        runtime.cfg.lora_model,
        *runtime.adapter_signature,
    )


def validate_tp_signatures(signatures: list[tuple[Any, ...]]) -> None:
    if len(signatures) <= 1:
        return
    ref = signatures[0]
    for rank, sig in enumerate(signatures[1:], start=1):
        if sig != ref:
            raise RuntimeError(
                f"spark_ds41 lora TP configuration mismatch between tp_rank=0 {ref} "
                f"and tp_rank={rank} {sig}."
            )


# ---------------------------------------------------------------------------
# Pure-TileLang execution helpers used by attention / moe / wo
# ---------------------------------------------------------------------------


def apply_wqa_wkv_lora_inplace(
    hidden_states: torch.Tensor,
    qr_kv: torch.Tensor,
    q_lora_rank: int,
    lora: ShardedLayerLoRA,
    lora_rows: torch.Tensor,
) -> torch.Tensor:
    if lora.wqakv is not None:
        return tilelang_lora.lora_bf16_add_inplace(
            hidden_states, lora.wqakv[0], lora.wqakv[1], lora_rows, qr_kv
        )
    if lora.wq_a is not None:
        tilelang_lora.lora_bf16_add_inplace(
            hidden_states, lora.wq_a[0], lora.wq_a[1], lora_rows, qr_kv[:, :q_lora_rank]
        )
    if lora.wkv is not None:
        tilelang_lora.lora_bf16_add_inplace(
            hidden_states, lora.wkv[0], lora.wkv[1], lora_rows, qr_kv[:, q_lora_rank:]
        )
    return qr_kv


def apply_bf16_lora_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    orig_shape = out.shape
    x_2d = x.reshape(-1, a.shape[0])
    out_2d = out.reshape(-1, b.shape[1])
    tilelang_lora.lora_bf16_add_inplace(x_2d, a, b, lora_rows, out_2d)
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(orig_shape))
    return out


def apply_bf16_lora_down_reduce(
    x: torch.Tensor,
    a: torch.Tensor,
    lora_rows: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x_2d = x.reshape(-1, a.shape[0])
    return tilelang_lora.lora_bf16_down_reduce(x_2d, a, lora_rows, out=out)


def apply_bf16_lora_up_inplace(
    mid: torch.Tensor,
    b: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    orig_shape = out.shape
    out_2d = out.reshape(-1, b.shape[1])
    tilelang_lora.lora_up_bf16_add_inplace(mid, b, lora_rows, out_2d)
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(orig_shape))
    return out


def apply_mxfp8_lora_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    lora_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    orig_shape = out.shape
    out_2d = out.reshape(rows, b.shape[1])
    tilelang_lora.lora_mxfp8_add_inplace(
        values, scales, rows, a, b, lora_rows, out_2d
    )
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(orig_shape))
    return out


def apply_grouped_wo_a_lora_inplace(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    lora_rows: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Grouped ``wo_a`` LoRA via pure-TileLang per-group BF16 LoRA."""
    _, groups, _ = x_groups.shape
    o_rank = int(b_groups.shape[2])
    for g in range(groups):
        x_g = x_groups[:, g, :].contiguous()
        z_g = z[:, g * o_rank : (g + 1) * o_rank].contiguous()
        tilelang_lora.lora_bf16_add_inplace(
            x_g, a_groups[g], b_groups[g], lora_rows, z_g
        )
        z[:, g * o_rank : (g + 1) * o_rank].copy_(z_g)
    return z


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate a DeepSeek-V4.1 LoRA adapter directory without a GPU."
    )
    parser.add_argument("path", help="LoRA adapter directory containing adapter_config.json")
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=5120)
    args = parser.parse_args(argv)

    bundle = load_lora_bundle(
        args.path,
        expected_hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )
    print(f"path = {str(Path(args.path).resolve())!r}")
    print(
        f"rank = {bundle.lora_rank}, lora_alpha = {bundle.lora_alpha}, "
        f"lora_scale = {bundle.lora_scale}, hidden_size = {bundle.hidden_size}, "
        f"fan_in_fan_out = {bundle.fan_in_fan_out}"
    )
    print(
        f"layers = {len(bundle.layers)} {sorted(bundle.layers)}, "
        f"targets = {list(bundle.target_modules)}"
    )
    if bundle.adapter_sha256 is not None:
        print(f"adapter_sha256 = {bundle.adapter_sha256}")


if __name__ == "__main__":
    main()
