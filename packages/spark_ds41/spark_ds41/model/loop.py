# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recurrent-depth loop adapter runtime and checkpoint validator for DeepSeek-V4.1.

Supports per-request row-masked execution under a dedicated served model name
(``VLLM_DS41_LOOP_MODEL``) alongside stock and GLP-steered requests in one
engine, in both ``1-Pass Anchor-Only`` (``is_1pass_anchor``) and multi-pass
(``depth >= 2``) modes across ``TP = 1..8`` and ``PP = 1, 2``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors
from torch import nn

from spark_ds41.direct_io import loop_endpoint
from spark_ds41.tilelang import loop as tilelang_loop

FORMAT_SUSHI_V1 = "sushi-dsv41-loop-v1"
ENTRY_EPS: float = tilelang_loop.ENTRY_EPS
LOOP_CD_MAX_GAIN: float = float(
    os.environ.get("VLLM_DS41_LOOP_CD_MAX_GAIN", str(tilelang_loop.LOOP_CD_MAX_GAIN))
)

_ACTIVE_LOOP_RUNTIME: LoopRuntime | None = None


def get_active_loop_runtime() -> LoopRuntime | None:
    return _ACTIVE_LOOP_RUNTIME


def set_active_loop_runtime(runtime: LoopRuntime | None) -> None:
    global _ACTIVE_LOOP_RUNTIME
    _ACTIVE_LOOP_RUNTIME = runtime


def _env_get(primary: str, fallback: str, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None and val.strip() != "":
        return val.strip()
    val = os.environ.get(fallback)
    if val is not None and val.strip() != "":
        return val.strip()
    return default


def _env_has(primary: str, fallback: str) -> bool:
    for name in (primary, fallback):
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return True
    return False


def _env_bool(primary: str, fallback: str, default: str = "0") -> bool:
    return _env_get(primary, fallback, default).lower() in ("1", "true", "yes", "on")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LoopConfig:
    loop_dir: str
    depth: int
    zero: bool = False
    cd_omega: float = 0.0
    cd_ref: str = "prev"
    anchor_only: bool = False
    anchor_1pass: bool = False
    reuse_topk: bool = False

    @property
    def is_1pass_anchor(self) -> bool:
        return bool(self.anchor_only and self.anchor_1pass and self.cd_omega == 0.0)

    @classmethod
    def from_env(cls) -> LoopConfig | None:
        loop_dir = _env_get("VLLM_DS41_LOOP_DIR", "DSV41_LOOP_DIR", "")
        served_loop_model = loop_endpoint.loop_model()
        want_anchor_1pass = _env_bool(
            "VLLM_DS41_LOOP_ANCHOR_1PASS", "DSV41_LOOP_ANCHOR_1PASS"
        ) or _env_bool(
            "VLLM_DS41_LOOP_1PASS_ANCHOR", "DSV41_LOOP_1PASS_ANCHOR"
        )
        default_depth = (
            "2"
            if (
                not _env_has("VLLM_DS41_LOOP_DEPTH", "DSV41_LOOP_DEPTH")
                and bool(loop_dir)
                and (served_loop_model is not None or want_anchor_1pass)
            )
            else "1"
        )
        depth_raw = _env_get("VLLM_DS41_LOOP_DEPTH", "DSV41_LOOP_DEPTH", default_depth)
        try:
            depth = int(depth_raw)
        except ValueError as exc:
            raise ValueError(
                f"VLLM_DS41_LOOP_DEPTH must be an integer, got {depth_raw!r}"
            ) from exc
        if depth < 1:
            raise ValueError(f"VLLM_DS41_LOOP_DEPTH must be >= 1, got {depth}")
        if not loop_dir:
            if depth > 1:
                raise ValueError(
                    f"VLLM_DS41_LOOP_DEPTH={depth} requires VLLM_DS41_LOOP_DIR to be set"
                )
            if served_loop_model is not None:
                raise ValueError(
                    f"VLLM_DS41_LOOP_MODEL={served_loop_model!r} requires VLLM_DS41_LOOP_DIR to be set"
                )
            if want_anchor_1pass:
                raise ValueError(
                    "VLLM_DS41_LOOP_ANCHOR_1PASS=1 requires VLLM_DS41_LOOP_DIR to be set"
                )
            return None

        zero = _env_bool("VLLM_DS41_LOOP_ZERO", "DSV41_LOOP_ZERO")
        try:
            cd_omega = float(
                _env_get("VLLM_DS41_LOOP_CD_OMEGA", "DSV41_LOOP_CD_OMEGA", "0.0")
            )
        except ValueError as exc:
            raise ValueError("VLLM_DS41_LOOP_CD_OMEGA must be a finite float") from exc
        if not math.isfinite(cd_omega):
            raise ValueError(
                f"VLLM_DS41_LOOP_CD_OMEGA must be finite, got {cd_omega!r}"
            )
        cd_ref = _env_get(
            "VLLM_DS41_LOOP_CD_REF", "DSV41_LOOP_CD_REF", "prev"
        ).lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(
                f"VLLM_DS41_LOOP_CD_REF must be 'prev' or 'first', got {cd_ref!r}"
            )
        anchor_only = _env_bool(
            "VLLM_DS41_LOOP_ANCHOR_ONLY", "DSV41_LOOP_ANCHOR_ONLY"
        ) or bool(want_anchor_1pass and cd_omega == 0.0)
        anchor_1pass = bool(
            anchor_only and want_anchor_1pass and cd_omega == 0.0 and depth >= 1
        )
        if anchor_1pass and depth < 2:
            depth = 2
        reuse_topk = _env_bool(
            "VLLM_DS41_LOOP_REUSE_TOPK", "DSV41_LOOP_REUSE_TOPK"
        )
        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
            anchor_1pass=anchor_1pass,
            reuse_topk=reuse_topk,
        )


LoopRuntimeConfig = LoopConfig


@dataclass
class WorkspaceEntry:
    gs: torch.Tensor  # [hc, D] float32
    gm: torch.Tensor  # [hc, D] float32
    a: torch.Tensor  # [2*D, r] float32
    b: torch.Tensor  # [r, D] float32
    is_zero: bool = False
    tanh_gs: torch.Tensor | None = None
    a_bf16: torch.Tensor | None = None
    a_anchor_bf16: torch.Tensor | None = None
    b_bf16: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.tanh_gs is None:
            self.tanh_gs = torch.tanh(self.gs.to(torch.float32)).contiguous()
        if self.a_bf16 is None:
            self.a_bf16 = self.a.to(torch.bfloat16).contiguous()
        if self.a_anchor_bf16 is None:
            d = self.gs.shape[-1]
            self.a_anchor_bf16 = (
                self.a_bf16[d:, :].contiguous()
                if self.a_bf16.shape[0] == 2 * d
                else self.a_bf16
            )
        if self.b_bf16 is None:
            self.b_bf16 = self.b.to(torch.bfloat16).contiguous()

    def bind(self, device: torch.device, *, anchor_only: bool) -> BoundWorkspaceEntry:
        # Keep the original device-side FP32 tanh and BF16 rounding. Only
        # transfer the anchor half of A when the state input is disabled.
        gs = self.gs.to(device=device, dtype=torch.float32)
        a = self.a
        if anchor_only and a.shape[0] == 2 * gs.shape[-1]:
            a = a[gs.shape[-1] :]

        def matrix(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=torch.float32).bfloat16().contiguous()

        return BoundWorkspaceEntry(
            tanh_gs=torch.zeros_like(gs) if anchor_only else torch.tanh(gs),
            gm=self.gm.to(device=device, dtype=torch.float32, copy=True).contiguous(),
            a_bf16=matrix(a),
            b_bf16=matrix(self.b),
            is_zero=(
                bool(torch.count_nonzero(self.gm) == 0) if anchor_only else self.is_zero
            ),
        )

    def anchor_only(self) -> WorkspaceEntry:
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        is_zero = bool(torch.count_nonzero(self.gm) == 0)
        return WorkspaceEntry(
            gs=gs_zero,
            gm=self.gm.clone(),
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
            tanh_gs=gs_zero.clone(),
        )


WorkspaceEntryWeights = WorkspaceEntry


@dataclass
class BoundWorkspaceEntry:
    """Only the operands read by the entry kernels survive binding."""

    tanh_gs: torch.Tensor
    gm: torch.Tensor
    a_bf16: torch.Tensor
    b_bf16: torch.Tensor
    is_zero: bool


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

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))

    def target_names(self) -> list[str]:
        names: list[str] = []
        for attr, label in (
            ("wq_a", "wq_a"),
            ("wkv", "wkv"),
            ("wq_b", "wq_b"),
            ("wo_a", "wo_a"),
            ("wo_b", "wo_b"),
            ("w1", "shexp_w1"),
            ("w3", "shexp_w3"),
            ("w2", "shexp_w2"),
        ):
            if getattr(self, attr) is not None:
                names.append(label)
        return names


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int
    passes: int
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntry]
    core_lora: dict[int, LayerLoRA]
    coda_lora: dict[int, LayerLoRA]
    coda_end: int | None = None

    def __post_init__(self) -> None:
        if self.coda_end is None:
            self.coda_end = max(
                [self.core_end, *(lid + 1 for lid in self.coda_lora.keys())]
            )

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntry:
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def zeroed(self) -> LoopAdapterBundle:
        z_entries = {
            q: WorkspaceEntry(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
                tanh_gs=torch.zeros_like(e.gs),
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
            )

        return LoopAdapterBundle(
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries=z_entries,
            core_lora={lid: z_layer(v) for lid, v in self.core_lora.items()},
            coda_lora={lid: z_layer(v) for lid, v in self.coda_lora.items()},
            coda_end=self.coda_end,
        )


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def _check_finite_pair(
    pair: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    expected_rank: int | None,
    label: str,
    grouped: bool = False,
) -> None:
    if pair is None:
        return
    a, b = pair
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError(f"{label}: non-finite LoRA tensor values")
    if grouped:
        if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
            raise ValueError(
                f"{label}: invalid grouped LoRA shapes {tuple(a.shape)} vs {tuple(b.shape)}"
            )
        if expected_rank is not None and a.shape[2] != expected_rank:
            raise ValueError(
                f"{label}: rank {a.shape[2]} != expected {expected_rank}"
            )
    else:
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(
                f"{label}: invalid LoRA shapes {tuple(a.shape)} vs {tuple(b.shape)}"
            )
        if expected_rank is not None and a.shape[1] != expected_rank:
            raise ValueError(
                f"{label}: rank {a.shape[1]} != expected {expected_rank}"
            )


def _validate_layer_lora(
    ll: LayerLoRA,
    *,
    hidden_size: int,
    expected_rank: int | None,
    label: str,
) -> None:
    for site in ("wq_a", "wq_b", "wkv", "wo_b", "w1", "w3", "w2"):
        _check_finite_pair(
            getattr(ll, site),
            expected_rank=expected_rank,
            label=f"{label}.{site}",
            grouped=False,
        )
    _check_finite_pair(
        ll.wo_a,
        expected_rank=expected_rank,
        label=f"{label}.wo_a",
        grouped=True,
    )
    for in_hidden_site in ("wq_a", "wkv", "w1", "w3"):
        p = getattr(ll, in_hidden_site)
        if p is not None and p[0].shape[0] != hidden_size:
            raise ValueError(
                f"{label}.{in_hidden_site}: A input dim {p[0].shape[0]} != hidden_size {hidden_size}"
            )
    for out_hidden_site in ("wo_b", "w2"):
        p = getattr(ll, out_hidden_site)
        if p is not None and p[1].shape[1] != hidden_size:
            raise ValueError(
                f"{label}.{out_hidden_site}: B output dim {p[1].shape[1]} != hidden_size {hidden_size}"
            )
    if ll.wq_a is not None and ll.wq_b is not None:
        if ll.wq_a[1].shape[1] != ll.wq_b[0].shape[0]:
            raise ValueError(
                f"{label}: wq_a output {ll.wq_a[1].shape[1]} != wq_b input {ll.wq_b[0].shape[0]}"
            )


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    *,
    hidden_size: int,
    expected_rank: int,
    n_groups: int = 8,
) -> dict[int, LayerLoRA]:
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if (ka in tensors) != (kb in tensors):
                raise ValueError(f"incomplete LoRA pair {pfx}{sub}")
            if ka in tensors and kb in tensors:
                setattr(
                    ll,
                    site,
                    (tensors[ka].to(torch.float32), tensors[kb].to(torch.float32)),
                )
        if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
            a_list, b_list = [], []
            for g in range(n_groups):
                ka = f"{pfx}attn.linears.wo_a.g{g}.lora_a"
                kb = f"{pfx}attn.linears.wo_a.g{g}.lora_b"
                if ka not in tensors or kb not in tensors:
                    raise ValueError(f"missing wo_a group {g} for layer {layer_id}")
                a_list.append(tensors[ka].to(torch.float32))
                b_list.append(tensors[kb].to(torch.float32))
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
        _validate_layer_lora(
            ll,
            hidden_size=hidden_size,
            expected_rank=expected_rank,
            label=f"loop.{part}.L{layer_id}",
        )
        out[layer_id] = ll
    return out


def _extract_layer_lora_from_sushi_adapter(
    adapter_dir: Path,
    *,
    hidden_size: int,
    expected_rank: int,
    declared_meta: dict[str, Any] | None = None,
) -> dict[int, LayerLoRA]:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(
            f"{adapter_dir}: missing adapter_config.json or adapter.safetensors"
        )
    cfg = json.loads(cfg_path.read_text())
    rank_cfg = int(cfg.get("rank", expected_rank))
    if rank_cfg != expected_rank:
        raise ValueError(
            f"{adapter_dir}: adapter rank {rank_cfg} != loop.json lora_rank {expected_rank}"
        )
    for sha_src, sha_val in (
        ("adapter_config.json", cfg.get("adapter_sha256")),
        (
            "loop.json",
            None if declared_meta is None else declared_meta.get("adapter_sha256"),
        ),
    ):
        if sha_val is not None:
            if not isinstance(sha_val, str) or not sha_val:
                raise ValueError(f"{adapter_dir}: invalid adapter_sha256 in {sha_src}")
            actual = _file_sha256(st_path)
            if actual != sha_val.lower():
                raise ValueError(
                    f"{st_path}: SHA-256 {actual} disagrees with {sha_src} ({sha_val})"
                )

    raw_layers = cfg.get("adapter_layers", cfg.get("layers"))
    if not isinstance(raw_layers, list):
        raise ValueError(f"{adapter_dir}/adapter_config.json: missing adapter_layers list")
    layer_ids = [int(x) for x in raw_layers]
    if declared_meta is not None and "layers" in declared_meta:
        decl_layers = [int(x) for x in declared_meta["layers"]]
        if sorted(decl_layers) != sorted(layer_ids):
            raise ValueError(
                f"{adapter_dir}: adapter_layers {layer_ids} disagrees with loop.json {decl_layers}"
            )
    n_groups = int(cfg.get("wo_a_groups", 8))
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))
    if declared_meta is not None and "targets" in declared_meta:
        decl_targets = list(declared_meta["targets"])
        if sorted(decl_targets) != sorted(expected_targets):
            raise ValueError(
                f"{adapter_dir}: targets {expected_targets} disagrees with loop.json {decl_targets}"
            )
    for tgt in expected_targets:
        if tgt not in _TARGET_TO_ATTR:
            raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")

    tensors = load_safetensors(str(st_path))
    allowed_attrs = {_TARGET_TO_ATTR[t] for t in expected_targets}

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {
            k: v
            for k, v in tensors.items()
            if any(k.startswith(p) for p in prefix_candidates)
        }
        if not layer_keys:
            raise ValueError(
                f"no LoRA tensors found for layer {layer_id} in {adapter_dir}"
            )

        def find_pair(
            patterns: tuple[str, ...],
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight")
                        or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight")
                        or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                if (ka is None) != (kb is None):
                    raise ValueError(
                        f"incomplete LoRA pair for {pat} in layer {layer_id} ({adapter_dir})"
                    )
                if ka is not None and kb is not None:
                    a = layer_keys[ka].to(torch.float32)
                    b = layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(
            ("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1")
        )
        ll.w3 = find_pair(
            ("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3")
        )
        ll.w2 = find_pair(
            ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2")
        )

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair(
                    (f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}")
                )
                if gp is None:
                    raise ValueError(
                        f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}"
                    )
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR[tgt]
            if getattr(ll, attr) is None:
                raise ValueError(
                    f"expected LoRA target {tgt!r} missing for layer {layer_id} in {adapter_dir}"
                )
        for attr in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2"):
            if getattr(ll, attr) is not None and attr not in allowed_attrs:
                raise ValueError(
                    f"undeclared LoRA target {attr!r} present in layer {layer_id} ({adapter_dir})"
                )

        _validate_layer_lora(
            ll,
            hidden_size=hidden_size,
            expected_rank=expected_rank,
            label=f"{adapter_dir.name}.L{layer_id}",
        )
        out[layer_id] = ll
    return out


def _validate_entry_tensors(
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    hc_mult: int,
    hidden_size: int,
    entry_rank: int,
    label: str,
) -> WorkspaceEntry:
    for name, t, expected in (
        ("gs", gs, (hc_mult, hidden_size)),
        ("gm", gm, (hc_mult, hidden_size)),
        ("a", a, (2 * hidden_size, entry_rank)),
        ("b", b, (entry_rank, hidden_size)),
    ):
        if tuple(t.shape) != expected:
            raise ValueError(
                f"{label}.{name}: shape {tuple(t.shape)} != expected {expected}"
            )
        if not torch.isfinite(t).all():
            raise ValueError(f"{label}.{name}: contains non-finite values")
    is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
    return WorkspaceEntry(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)


def _load_from_trainer_loop_dir(loop_dir: Path) -> LoopAdapterBundle:
    cfg: dict[str, Any] = json.loads((loop_dir / "loop_config.json").read_text())
    spec = cfg["spec"]
    if spec.get("lora_mode") != "stem":
        raise ValueError(
            f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}"
        )
    st_path = loop_dir / "loop.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"{loop_dir}: missing loop.safetensors")
    tensors = load_safetensors(str(st_path))

    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    passes = int(spec["passes"])
    lora_rank = int(spec["lora_rank"])
    if core_start <= 0 or core_end <= core_start:
        raise ValueError(f"invalid core range [{core_start}, {core_end})")
    if passes < 1:
        raise ValueError(f"invalid passes={passes}")
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    if not math.isfinite(lora_scale) or lora_scale < 0:
        raise ValueError(f"invalid lora_scale={lora_scale!r}")
    control = bool(tcfg.get("control", False))
    if passes < 2 and not control:
        raise ValueError(f"passes={passes} requires control=True or passes >= 2")

    entries: dict[int, WorkspaceEntry] = {}
    hc_mult = int(spec.get("hc_mult", 0))
    hidden_size = int(spec.get("hidden", 0))
    entry_rank = int(spec.get("entry_rank", 0))
    for q in range(1, passes):
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm = tensors[f"loop.entry.p{q}.gm"].to(torch.float32)
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
        if q == 1:
            if hc_mult <= 0 or hidden_size <= 0:
                hc_mult, hidden_size = int(gs.shape[0]), int(gs.shape[1])
            if entry_rank <= 0:
                entry_rank = int(a.shape[1])
        entries[q] = _validate_entry_tensors(
            gs,
            gm,
            a,
            b,
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            entry_rank=entry_rank,
            label=f"loop.entry.p{q}",
        )
    if not entries:
        if hc_mult <= 0:
            hc_mult = 4
        if hidden_size <= 0:
            hidden_size = 5120
        if entry_rank <= 0:
            entry_rank = 128

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )
    core_lora = _extract_layer_lora_from_loop_tensors(
        tensors,
        "core",
        core_layers,
        hidden_size=hidden_size,
        expected_rank=lora_rank,
    )
    coda_lora = _extract_layer_lora_from_loop_tensors(
        tensors,
        "coda",
        coda_layers,
        hidden_size=hidden_size,
        expected_rank=lora_rank,
    )
    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    fmt = meta.get("format")
    if fmt is not None and fmt != FORMAT_SUSHI_V1:
        raise ValueError(
            f"{export_dir}/loop.json: unsupported format {fmt!r}, expected {FORMAT_SUSHI_V1!r}"
        )
    lora_round = meta.get("lora_round", "trainer")
    if lora_round != "trainer":
        raise ValueError(
            f"{export_dir}/loop.json: unsupported lora_round {lora_round!r}, expected 'trainer'"
        )
    if bool(meta.get("delta_rms_match", False)):
        raise ValueError(
            f"{export_dir}/loop.json: delta_rms_match=True is not supported"
        )

    core_pair = meta.get("core")
    if not isinstance(core_pair, list) or len(core_pair) != 2:
        raise ValueError(f"{export_dir}/loop.json: invalid core range {core_pair!r}")
    core_start, core_end = int(core_pair[0]), int(core_pair[1])
    if core_start <= 0 or core_end <= core_start:
        raise ValueError(
            f"{export_dir}/loop.json: invalid core bounds [{core_start}, {core_end})"
        )
    passes = int(meta["passes"])
    hidden_size = int(meta["hidden"])
    hc_mult = int(meta["hc_mult"])
    entry_rank = int(meta["entry_rank"])
    lora_rank = int(meta["lora_rank"])
    lora_scale = float(meta["lora_scale"])
    control = bool(meta.get("control", False))
    if passes < 1 or (passes < 2 and not control):
        raise ValueError(
            f"{export_dir}/loop.json: invalid passes={passes} (control={control})"
        )
    if hidden_size <= 0 or hc_mult <= 0 or entry_rank <= 0 or lora_rank <= 0:
        raise ValueError(f"{export_dir}/loop.json: non-positive geometry dimensions")
    if not math.isfinite(lora_scale) or lora_scale < 0:
        raise ValueError(f"{export_dir}/loop.json: invalid lora_scale={lora_scale!r}")

    entry_path = export_dir / "entry.safetensors"
    if not entry_path.is_file():
        raise FileNotFoundError(f"{export_dir}: missing entry.safetensors")
    entry_sha = meta.get("entry_sha256")
    if entry_sha is not None:
        if not isinstance(entry_sha, str) or not entry_sha:
            raise ValueError(f"{export_dir}/loop.json: invalid entry_sha256")
        actual_sha = _file_sha256(entry_path)
        if actual_sha != entry_sha.lower():
            raise ValueError(
                f"{entry_path}: SHA-256 {actual_sha} disagrees with loop.json ({entry_sha})"
            )

    et = load_safetensors(str(entry_path))
    entries: dict[int, WorkspaceEntry] = {}
    for q in range(1, passes):
        for suffix in ("gs", "gm", "a", "b"):
            if f"entry.p{q}.{suffix}" not in et:
                raise ValueError(
                    f"{entry_path}: missing tensor 'entry.p{q}.{suffix}'"
                )
        entries[q] = _validate_entry_tensors(
            et[f"entry.p{q}.gs"].to(torch.float32),
            et[f"entry.p{q}.gm"].to(torch.float32),
            et[f"entry.p{q}.a"].to(torch.float32),
            et[f"entry.p{q}.b"].to(torch.float32),
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            entry_rank=entry_rank,
            label=f"entry.p{q}",
        )

    adapters_meta = meta.get("adapters") or {}
    core_decl = adapters_meta.get("core") if isinstance(adapters_meta, dict) else None
    coda_decl = adapters_meta.get("coda") if isinstance(adapters_meta, dict) else None

    core_lora = (
        _extract_layer_lora_from_sushi_adapter(
            export_dir / "core",
            hidden_size=hidden_size,
            expected_rank=lora_rank,
            declared_meta=core_decl,
        )
        if (
            (export_dir / "core" / "adapter_config.json").is_file()
            or core_decl is not None
        )
        else {}
    )
    coda_lora = (
        _extract_layer_lora_from_sushi_adapter(
            export_dir / "coda",
            hidden_size=hidden_size,
            expected_rank=lora_rank,
            declared_meta=coda_decl,
        )
        if (
            (export_dir / "coda" / "adapter_config.json").is_file()
            or coda_decl is not None
        )
        else {}
    )
    for lid in core_lora:
        if not (core_start <= lid < core_end):
            raise ValueError(
                f"{export_dir}: core LoRA layer {lid} outside [{core_start}, {core_end})"
            )
    for lid in coda_lora:
        if lid < core_end:
            raise ValueError(
                f"{export_dir}: coda LoRA layer {lid} precedes core_end={core_end}"
            )

    coda_field = meta.get("coda")
    coda_end = core_end
    if isinstance(coda_field, list) and coda_field:
        coda_end = max(coda_end, max(int(x) + 1 for x in coda_field))
    if coda_lora:
        coda_end = max(coda_end, max(lid + 1 for lid in coda_lora))

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
        coda_end=coda_end,
    )


def load_loop_bundle(path: str | Path, *, zero: bool = False) -> LoopAdapterBundle:
    p = Path(path)
    if (p / "loop.json").is_file():
        bundle = _load_from_sushi_export_dir(p)
    elif (p / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p / "loop")
    else:
        raise FileNotFoundError(
            f"{p}: expected loop.json, loop_config.json, or loop/loop_config.json"
        )
    return bundle.zeroed() if zero else bundle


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
    ) -> None:
        self.scale = float(scale)
        eff_moe_rank = tp_rank if moe_shard_rank is None else int(moe_shard_rank)

        def mv_a(t: torch.Tensor) -> torch.Tensor:
            return t.to(dtype=torch.bfloat16).clone().contiguous().to(device=device)

        def mv_b(t: torch.Tensor) -> torch.Tensor:
            scaled = t.to(dtype=torch.float32) * float(scale)
            return scaled.to(dtype=torch.bfloat16).clone().contiguous().to(device=device)

        # wq_a and wkv are replicated across TP (needed by indexer even when
        # n_local_groups == 0 on trailing uneven-TP ranks).
        # The fused path never reads separate Q and KV weights.
        self.wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
        self.wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.wq_a is not None and raw.wkv is not None:
            aq, bq = raw.wq_a
            ak, bk = raw.wkv
            rq, nq = bq.shape
            rk, nk = bk.shape
            a_cat = mv_a(torch.cat((aq, ak), dim=1))
            b_blk_f32 = torch.zeros((rq + rk, nq + nk), dtype=torch.float32)
            b_blk_f32[:rq, :nq] = bq.to(torch.float32) * float(scale)
            b_blk_f32[rq:, nq:] = bk.to(torch.float32) * float(scale)
            b_blk = (
                b_blk_f32.to(dtype=torch.bfloat16)
                .clone()
                .contiguous()
                .to(device=device)
            )
            self.wqakv: tuple[torch.Tensor, torch.Tensor] | None = (a_cat, b_blk)
        else:
            self.wqakv = None
            if raw.wq_a is not None:
                self.wq_a = (mv_a(raw.wq_a[0]), mv_b(raw.wq_a[1]))
            if raw.wkv is not None:
                self.wkv = (mv_a(raw.wkv[0]), mv_b(raw.wkv[1]))

        g0 = int(group_start)
        g1 = g0 + int(group_count)

        if raw.wq_b is not None and group_count > 0:
            q0 = g0 * heads_per_group * head_dim
            q1 = g1 * heads_per_group * head_dim
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(raw.wq_b[0]),
                mv_b(slice_column_range(raw.wq_b[1], q0, q1)),
            )
        else:
            self.wq_b = None

        if raw.wo_a is not None and group_count > 0:
            a_g, b_g = raw.wo_a
            if g1 > a_g.shape[0]:
                pad_g = g1 - a_g.shape[0]
                a_g = torch.cat(
                    (a_g, a_g.new_zeros((pad_g, a_g.shape[1], a_g.shape[2]))), dim=0
                )
                b_g = torch.cat(
                    (b_g, b_g.new_zeros((pad_g, b_g.shape[1], b_g.shape[2]))), dim=0
                )
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(a_g[g0:g1]),
                mv_b(b_g[g0:g1]),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None and group_count > 0:
            o0 = g0 * o_lora_rank
            o1 = g1 * o_lora_rank
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(slice_row_range(raw.wo_b[0], o0, o1)),
                mv_b(raw.wo_b[1]),
            )
        else:
            self.wo_b = None

        self.w1: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w3: tuple[torch.Tensor, torch.Tensor] | None = None
        self.w2: tuple[torch.Tensor, torch.Tensor] | None = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA has shared_experts weights, but shared_experts module is absent."
            )
        if shexp_local_inter is not None and shexp_local_inter > 0:
            stride = shexp_local_inter if shexp_stride is None else int(shexp_stride)
            if raw.w1 is not None:
                self.w1 = (
                    mv_a(raw.w1[0]),
                    mv_b(
                        pad_and_slice_column(
                            raw.w1[1],
                            eff_moe_rank,
                            tp_size,
                            shexp_local_inter,
                            partition_stride=stride,
                        )
                    ),
                )
            if raw.w3 is not None:
                self.w3 = (
                    mv_a(raw.w3[0]),
                    mv_b(
                        pad_and_slice_column(
                            raw.w3[1],
                            eff_moe_rank,
                            tp_size,
                            shexp_local_inter,
                            partition_stride=stride,
                        )
                    ),
                )
            if raw.w2 is not None:
                self.w2 = (
                    mv_a(
                        pad_and_slice_row(
                            raw.w2[0],
                            eff_moe_rank,
                            tp_size,
                            shexp_local_inter,
                            partition_stride=stride,
                        )
                    ),
                    mv_b(raw.w2[1]),
                )
        self.shexp_w2 = self.w2
        self.shexp_mxfp8 = shexp_mxfp8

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
            # Match the activation consumed by the shared expert in moe.py.
            shexp_mxfp8=(
                getattr(activation, "forward_mxfp8", None) is not None
                and getattr(down, "tilelang_mxfp8_input", False)
            ),
        )

    def collect_kernel_shapes(
        self,
        bf16_shapes: set[tuple[int, int, int]],
        mxfp8_shapes: set[tuple[int, int, int]],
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
            bf16_shapes.add(
                (
                    int(self.wq_b[0].shape[0]),
                    int(self.wq_b[0].shape[1]),
                    int(self.wq_b[1].shape[1]),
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

        if self.w1 is not None or self.w3 is not None:
            for p in (self.w1, self.w3, self.w2):
                if p is not None:
                    bf16_shapes.add(
                        (int(p[0].shape[0]), int(p[0].shape[1]), int(p[1].shape[1]))
                    )
        elif self.w2 is not None:
            shapes = mxfp8_shapes if self.shexp_mxfp8 else bf16_shapes
            a, b = self.w2
            shapes.add((int(a.shape[0]), int(a.shape[1]), int(b.shape[1])))


def _extract_stage_bounds(spec: Any) -> tuple[int, int, int]:
    if isinstance(spec, LoopRuntime):
        spec = spec.bundle
    elif isinstance(spec, LoopConfig):
        spec = load_loop_bundle(spec.loop_dir, zero=spec.zero)
    if isinstance(spec, LoopAdapterBundle):
        core_start = int(spec.core_start)
        core_end = int(spec.core_end)
        coda_end = int(
            spec.coda_end
            if spec.coda_end is not None
            else max([core_end, *(lid + 1 for lid in spec.coda_lora.keys())])
        )
        return core_start, core_end, coda_end
    core_start = int(getattr(spec, "core_start"))
    core_end = int(getattr(spec, "core_end"))
    coda_lora = getattr(spec, "coda_lora", {}) or {}
    coda_end = int(
        getattr(spec, "coda_end", None)
        or max([core_end, *(int(lid) + 1 for lid in coda_lora)])
    )
    return core_start, core_end, coda_end


def classify_pp_stage(arg0: Any, arg1: Any, arg2: Any) -> str:
    """Classify a pipeline stage ``[start_layer, end_layer)`` for the loop runtime.

    Accepts ``classify_pp_stage(start_layer, end_layer, lcfg_or_bundle)`` (canonical)
    as well as ``classify_pp_stage(bundle, start_layer, end_layer)``.
    Returns ``"prelude_only"`` (e.g. ``[0, 20)``) or ``"full"`` (e.g. ``[20, 40)`` or
    ``[0, 40)``), and raises ``ValueError`` for any cut inside
    ``[core_start - 1, coda_end)``.
    """
    if (
        isinstance(arg0, int)
        and not isinstance(arg0, bool)
        and isinstance(arg1, int)
        and not isinstance(arg1, bool)
    ):
        start_layer, end_layer, spec = int(arg0), int(arg1), arg2
    elif (
        isinstance(arg1, int)
        and not isinstance(arg1, bool)
        and isinstance(arg2, int)
        and not isinstance(arg2, bool)
    ):
        spec, start_layer, end_layer = arg0, int(arg1), int(arg2)
    else:
        raise TypeError(
            "classify_pp_stage expects (start_layer, end_layer, lcfg) or (bundle, start_layer, end_layer)"
        )
    if end_layer <= start_layer:
        raise ValueError(f"invalid empty stage [{start_layer}, {end_layer})")

    core_start, core_end, coda_end = _extract_stage_bounds(spec)
    required_start = max(0, core_start - 1)
    if end_layer <= required_start:
        return "prelude_only"
    if start_layer <= required_start and end_layer >= coda_end:
        return "full"
    raise ValueError(
        f"spark_ds41 loop requires prelude exit L{required_start}, core [{core_start}, {core_end}), "
        f"and coda [..{coda_end}) on a single PP stage; got stage [{start_layer}, {end_layer})."
    )


class LoopRuntime(nn.Module):
    """Per-rank loop weights, persistent row-mark buffer, and per-step active flags."""

    def __init__(
        self,
        cfg: LoopConfig,
        bundle: LoopAdapterBundle,
        max_tokens: int = 16384,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.bundle = bundle
        # Preserve the TP check after releasing the checkpoint tensors.
        entry_digests = tuple(
            (
                q,
                round(float(ew.gs.abs().sum().item()), 4),
                round(float(ew.gm.abs().sum().item()), 4),
            )
            for q, ew in sorted(bundle.entries.items())
        )
        self.adapter_signature = (
            tuple(sorted(bundle.core_lora)),
            tuple(sorted(bundle.coda_lora)),
            entry_digests,
        )
        self.max_tokens = max(1, int(max_tokens))
        self.register_buffer(
            "rows",
            torch.zeros(self.max_tokens, dtype=torch.int32),
            persistent=False,
        )
        self.step_active: bool = False
        self.step_all_loop: bool = False
        self.loop_steps = 0  # Includes steps without speculative drafts.
        self.is_1pass_anchor: bool = bool(
            cfg.anchor_only and cfg.anchor_1pass and cfg.cd_omega == 0.0
        )
        self.device_entries: dict[int, BoundWorkspaceEntry] = {}
        self.sharded_layers: dict[int, ShardedLayerLoRA] = {}
        self.extra_bf16_lora_shapes: set[tuple[int, int, int]] = set()
        self.weights_bound: bool = False
        self._active_rows: torch.Tensor | None = None

    def current_rows(self, num_tokens: int) -> torch.Tensor:
        active = self._active_rows
        if active is not None:
            if num_tokens > active.shape[0]:
                raise ValueError(
                    f"LoopRuntime active_rows holds {active.shape[0]} rows, got {num_tokens}"
                )
            return active[:num_tokens]
        return self.step_rows(num_tokens)

    def step_rows(self, num_tokens: int) -> torch.Tensor:
        if num_tokens > self.rows.shape[0]:
            raise ValueError(
                f"LoopRuntime marks at most {self.rows.shape[0]} rows, got {num_tokens}"
            )
        return self.rows[:num_tokens]

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntry | BoundWorkspaceEntry:
        slot = min(pass_idx, self.bundle.passes - 1)
        if slot in self.device_entries:
            return self.device_entries[slot]
        return self.bundle.entry_for_pass(pass_idx)

    def bind_to_model(self, model: Any, tp_rank: int, tp_size: int) -> str:
        if self.weights_bound:
            return ""
        bundle = self.bundle
        cfg = self.cfg
        stage_role = classify_pp_stage(model.start_layer, model.end_layer, bundle)
        # Do not mutate a caller's bundle. Keep only geometry and flags once
        # all local weights have been materialized successfully.
        metadata = replace(bundle, entries={}, core_lora={}, coda_lora={})
        if stage_role == "prelude_only":
            self.bundle = metadata
            self.weights_bound = True
            return ""
        sample_layer = model.layers[bundle.core_start]
        device = sample_layer.attn_norm.weight.device
        if self.rows.is_meta or self.rows.device != device:
            self.register_buffer(
                "rows",
                torch.zeros(self.max_tokens, dtype=torch.int32, device=device),
                persistent=False,
            )

        self.device_entries = {
            q: ew.bind(device, anchor_only=cfg.anchor_only)
            for q, ew in bundle.entries.items()
        }
        self.sharded_layers.clear()

        def bind_layer(lid: int, raw: LayerLoRA) -> None:
            layer = model.layers[lid]
            attn = getattr(layer, "attn", None)
            if attn is None:
                return
            sharded = ShardedLayerLoRA.from_layer_modules(
                raw,
                scale=bundle.lora_scale,
                attn=attn,
                ffn=layer.ffn,
                tp_rank=tp_rank,
                tp_size=tp_size,
                device=device,
            )
            self.sharded_layers[lid] = sharded
            attn._dsv41_lora = sharded
            attn._dsv41_loop_runtime = self
            shexp = getattr(layer.ffn, "shared_experts", None)
            if shexp is not None:
                shexp._dsv41_lora = sharded
                shexp._dsv41_loop_runtime = self

        for lid, raw in bundle.core_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)
        for lid, raw in bundle.coda_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)

        self.bundle = metadata
        self.weights_bound = True
        return (
            f"spark_ds41 loop bound on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} 1pass_anchor={self.is_1pass_anchor} zero={cfg.zero} "
            f"cd_omega={cfg.cd_omega:.3f} cd_ref={cfg.cd_ref} anchor_only={cfg.anchor_only} "
            f"core=[{bundle.core_start},{bundle.core_end}) "
            f"entries={len(self.device_entries)} core_lora={len(bundle.core_lora)} "
            f"coda_lora={len(bundle.coda_lora)})"
        )

    def reserve_profile_scratch(self, max_num_tokens: int | None = None) -> int:
        tokens = int(max_num_tokens) if max_num_tokens is not None else self.max_tokens
        return tilelang_loop.reserve_loop_workspace(tokens)

    def declare_kernels(self) -> None:
        bf16_shapes: set[tuple[int, int, int]] = set(self.extra_bf16_lora_shapes)
        mxfp8_shapes: set[tuple[int, int, int]] = set()
        for sharded in self.sharded_layers.values():
            sharded.collect_kernel_shapes(bf16_shapes, mxfp8_shapes)
        tilelang_loop.declare_loop_kernels(
            bf16_lora_shapes=bf16_shapes,
            mxfp8_lora_shapes=mxfp8_shapes,
            hidden_size=self.bundle.hidden_size,
            hc_mult=self.bundle.hc_mult,
            entry_rank=self.bundle.entry_rank,
            anchor_only=bool(self.cfg.anchor_only),
            enable_cd=bool(self.cfg.cd_omega != 0.0 and not self.is_1pass_anchor),
            enable_2pass=bool(not self.is_1pass_anchor),
            enable_dspark_select=True,
        )


def create_loop_runtime(
    hidden_size: int,
    hc_mult: int,
    max_tokens: int = 16384,
    *,
    logger: Any = None,
) -> LoopRuntime | None:
    """Create ``LoopRuntime`` from environment, or return ``None`` when inert."""
    cfg = LoopConfig.from_env()
    if cfg is None:
        return None
    bundle = load_loop_bundle(cfg.loop_dir, zero=cfg.zero)
    if bundle.hidden_size != hidden_size or bundle.hc_mult != hc_mult:
        raise ValueError(
            f"loop adapter geometry (hidden={bundle.hidden_size}, hc_mult={bundle.hc_mult}) "
            f"does not match model (hidden={hidden_size}, hc_mult={hc_mult})"
        )
    if cfg.depth == 1 and not bundle.control and not cfg.anchor_1pass:
        if logger is not None:
            logger.info(
                "spark_ds41 loop depth=1 (stock mode, dir=%s): staying inert for bitwise identity.",
                cfg.loop_dir,
            )
        return None
    rt = LoopRuntime(cfg, bundle, max_tokens=max_tokens)
    if logger is not None:
        logger.info(
            "spark_ds41 loop enabled: dir=%s depth=%d 1pass_anchor=%s zero=%s "
            "cd_omega=%.3f cd_ref=%s anchor_only=%s core=[%d,%d) coda_end=%d "
            "trained_passes=%d scale=%.3f control=%s served_model=%r",
            cfg.loop_dir,
            cfg.depth,
            rt.is_1pass_anchor,
            cfg.zero,
            cfg.cd_omega,
            cfg.cd_ref,
            cfg.anchor_only,
            bundle.core_start,
            bundle.core_end,
            bundle.coda_end,
            bundle.passes,
            bundle.lora_scale,
            bundle.control,
            loop_endpoint.loop_model(),
        )
    return rt


def loop_tp_signature(
    runtime: LoopRuntime | None, *, stage_role: str = "inert"
) -> tuple[Any, ...]:
    if runtime is None:
        return ("inert",)
    cfg = runtime.cfg
    bundle = runtime.bundle
    mtp_env = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    return (
        stage_role,
        cfg.depth,
        rt_1pass := runtime.is_1pass_anchor,
        cfg.zero,
        round(cfg.cd_omega, 6),
        cfg.cd_ref,
        cfg.anchor_only,
        rt_1pass,
        cfg.reuse_topk,
        bundle.core_start,
        bundle.core_end,
        bundle.coda_end,
        bundle.passes,
        round(bundle.lora_scale, 6),
        bundle.control,
        *runtime.adapter_signature,
        mtp_env,
    )


def validate_tp_signatures(signatures: list[tuple[Any, ...]]) -> None:
    if len(signatures) <= 1:
        return
    ref = signatures[0]
    for rank, sig in enumerate(signatures[1:], start=1):
        if sig != ref:
            raise RuntimeError(
                f"spark_ds41 loop TP configuration mismatch between tp_rank=0 {ref} "
                f"and tp_rank={rank} {sig}."
            )


def set_layer_lora_active(layer: Any, active: bool) -> None:
    if hasattr(layer.attn, "_dsv41_lora_active"):
        layer.attn._dsv41_lora_active = active
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is not None and hasattr(shexp, "_dsv41_lora_active"):
        shexp._dsv41_lora_active = active


def set_layer_swa_pass(layer: Any, pass_idx: int) -> None:
    attn = layer.attn
    if pass_idx == 0:
        attn.swa_cache_layer = attn._base_swa_cache_layer
    else:
        attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]


# ---------------------------------------------------------------------------
# Pure-TileLang execution helpers used by model / attention / moe / wo / dspark
# ---------------------------------------------------------------------------


def apply_wqa_wkv_lora_inplace(
    hidden_states: torch.Tensor,
    qr_kv: torch.Tensor,
    q_lora_rank: int,
    lora: ShardedLayerLoRA,
    loop_rows: torch.Tensor,
) -> torch.Tensor:
    if lora.wqakv is not None:
        return tilelang_loop.loop_lora_bf16_add_inplace(
            hidden_states, lora.wqakv[0], lora.wqakv[1], loop_rows, qr_kv
        )
    if lora.wq_a is not None:
        tilelang_loop.loop_lora_bf16_add_inplace(
            hidden_states, lora.wq_a[0], lora.wq_a[1], loop_rows, qr_kv[:, :q_lora_rank]
        )
    if lora.wkv is not None:
        tilelang_loop.loop_lora_bf16_add_inplace(
            hidden_states, lora.wkv[0], lora.wkv[1], loop_rows, qr_kv[:, q_lora_rank:]
        )
    return qr_kv


def apply_bf16_lora_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    loop_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    orig_shape = out.shape
    x_2d = x.reshape(-1, a.shape[0])
    out_2d = out.reshape(-1, b.shape[1])
    tilelang_loop.loop_lora_bf16_add_inplace(x_2d, a, b, loop_rows, out_2d)
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(orig_shape))
    return out


def apply_mxfp8_lora_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    loop_rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    orig_shape = out.shape
    out_2d = out.reshape(rows, b.shape[1])
    tilelang_loop.loop_lora_mxfp8_add_inplace(
        values, scales, rows, a, b, loop_rows, out_2d
    )
    if out_2d.data_ptr() != out.data_ptr():
        out.copy_(out_2d.view(orig_shape))
    return out


def apply_grouped_wo_a_lora_inplace(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    loop_rows: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """8-target grouped ``wo_a`` LoRA via pure-TileLang per-group BF16 LoRA."""
    rows, groups, _ = x_groups.shape
    o_rank = int(b_groups.shape[2])
    for g in range(groups):
        x_g = x_groups[:, g, :].contiguous()
        z_g = z[:, g * o_rank : (g + 1) * o_rank].contiguous()
        tilelang_loop.loop_lora_bf16_add_inplace(
            x_g, a_groups[g], b_groups[g], loop_rows, z_g
        )
        z[:, g * o_rank : (g + 1) * o_rank].copy_(z_g)
    return z


def entry_apply_with_weights(
    anchor: torch.Tensor,
    state: torch.Tensor,
    ew: WorkspaceEntry | BoundWorkspaceEntry,
    loop_rows: torch.Tensor,
    *,
    anchor_only: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    assert ew.tanh_gs is not None and ew.a_bf16 is not None and ew.b_bf16 is not None
    a_mat = (
        ew.a_anchor_bf16
        if anchor_only and isinstance(ew, WorkspaceEntry) and ew.a_anchor_bf16 is not None
        else ew.a_bf16
    )
    return tilelang_loop.loop_entry_apply(
        anchor,
        state,
        ew.tanh_gs,
        ew.gm,
        a_mat,
        ew.b_bf16,
        loop_rows,
        anchor_only=anchor_only,
        out=out,
        eps=ENTRY_EPS,
    )


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    loop_rows: torch.Tensor | None = None,
    *,
    anchor_only: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if loop_rows is None:
        loop_rows = torch.ones(anchor.shape[0], dtype=torch.int32, device=anchor.device)
    t_gs = torch.tanh(gs.to(torch.float32)).contiguous()
    a_bf16 = a.to(torch.bfloat16).contiguous()
    b_bf16 = b.to(torch.bfloat16).contiguous()
    return tilelang_loop.loop_entry_apply(
        anchor,
        s,
        t_gs,
        gm.to(torch.float32).contiguous(),
        a_bf16,
        b_bf16,
        loop_rows,
        anchor_only=anchor_only,
        out=out,
        eps=ENTRY_EPS,
    )


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    loop_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    if omega == 0.0:
        return final
    if loop_rows is None:
        loop_rows = torch.ones(final.shape[0], dtype=torch.int32, device=final.device)
    return tilelang_loop.loop_cd_apply(
        final,
        ref,
        loop_rows,
        omega,
        max_gain=LOOP_CD_MAX_GAIN,
        eps=ENTRY_EPS,
    )


# ---------------------------------------------------------------------------
# Optional DSpark mtp.0.main_proj folded Block-32 FP8 sidecar loader
# ---------------------------------------------------------------------------


def _read_loop_control_flag(loop_dir: Path) -> bool:
    if (loop_dir / "loop.json").is_file():
        meta = json.loads((loop_dir / "loop.json").read_text())
        return bool(meta.get("control", False))
    cfg_path = (
        loop_dir / "loop_config.json"
        if (loop_dir / "loop_config.json").is_file()
        else loop_dir / "loop" / "loop_config.json"
    )
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        tcfg = (cfg.get("training") or {}).get("cfg") or {}
        return bool(tcfg.get("control", False))
    return False


def resolve_optional_mtp_folded_path(
    cfg: LoopConfig | None = None,
) -> Path | None:
    if cfg is None:
        cfg = LoopConfig.from_env()
    if cfg is None or cfg.zero:
        return None
    control = _read_loop_control_flag(Path(cfg.loop_dir)) if cfg.depth == 1 else False
    if cfg.depth == 1 and not control and not cfg.anchor_1pass:
        return None
    explicit = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    if explicit.lower() in ("0", "false", "no", "off", "none"):
        return None
    base = Path(cfg.loop_dir)
    candidates: list[Path] = []
    if explicit:
        cand = Path(explicit)
        if not cand.is_file() and not cand.is_absolute():
            cand = base / cand
        if cand.is_file():
            candidates.append(cand)
    else:
        if cfg.cd_omega != 0.0:
            candidates.append(
                base / f"mtp_main_proj_folded_fp8_t{cfg.depth}_cd.safetensors"
            )
        candidates.append(base / f"mtp_main_proj_folded_fp8_t{cfg.depth}.safetensors")
        candidates.append(base / "mtp_main_proj_folded_fp8_t2.safetensors")
        candidates.append(base / "mtp_main_proj_folded_fp8.safetensors")
    return next((c for c in candidates if c.is_file()), None)


def load_optional_mtp_folded_fp8(
    path: str | Path | None = None,
    *,
    logger: Any = None,
) -> dict[str, torch.Tensor] | None:
    """Load Block-32 FP8 (``F8_E4M3 + F8_E8M0``) folded ``mtp.0.main_proj`` tensors."""
    chosen = Path(path) if path is not None else resolve_optional_mtp_folded_path()
    if chosen is None or not chosen.is_file():
        return None

    out: dict[str, torch.Tensor] = {}
    with chosen.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base_off = 8 + hlen
        for key in ("mtp.0.main_proj.weight", "mtp.0.main_proj.scale"):
            if key not in hdr:
                continue
            info = hdr[key]
            s0, s1 = info["data_offsets"]
            f.seek(base_off + s0)
            raw = bytearray(f.read(s1 - s0))
            sh = tuple(int(x) for x in info["shape"])
            dt = info["dtype"]
            if dt == "F8_E4M3":
                out[key] = (
                    torch.frombuffer(raw, dtype=torch.uint8)
                    .clone()
                    .view(torch.float8_e4m3fn)
                    .reshape(sh)
                )
            elif dt == "F8_E8M0":
                out[key] = (
                    torch.frombuffer(raw, dtype=torch.uint8)
                    .clone()
                    .view(torch.float8_e8m0fnu)
                    .reshape(sh)
                )
            elif dt == "U8":
                out[key] = torch.frombuffer(raw, dtype=torch.uint8).clone().reshape(sh)
            elif dt == "BF16":
                out[key] = (
                    torch.frombuffer(raw, dtype=torch.bfloat16).clone().reshape(sh)
                )
            elif dt == "F32":
                out[key] = (
                    torch.frombuffer(raw, dtype=torch.float32).clone().reshape(sh)
                )
            else:
                raise ValueError(f"{chosen}: unsupported dtype {dt!r} for {key}")
    if "mtp.0.main_proj.weight" not in out or "mtp.0.main_proj.scale" not in out:
        return None
    if logger is not None:
        logger.info(
            "spark_ds41 DSpark separate folded Block-32 FP8 loop_main_proj loaded from %s",
            chosen,
        )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate a DeepSeek-V4.1 recurrent-depth loop checkpoint directory without a GPU."
    )
    parser.add_argument("path", help="Loop adapter directory containing loop.json")
    parser.add_argument("--num-layers", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--hc-mult", type=int, default=4)
    parser.add_argument("--pp-cut", type=int, default=20)
    args = parser.parse_args(argv)

    bundle = load_loop_bundle(args.path)
    if bundle.hidden_size != args.hidden_size or bundle.hc_mult != args.hc_mult:
        raise ValueError(
            f"{args.path}: adapter geometry (hidden={bundle.hidden_size}, hc_mult={bundle.hc_mult}) "
            f"disagrees with expected (hidden={args.hidden_size}, hc_mult={args.hc_mult})"
        )
    if bundle.coda_end > args.num_layers:
        raise ValueError(
            f"{args.path}: coda_end={bundle.coda_end} exceeds num_layers={args.num_layers}"
        )
    pp1_role = classify_pp_stage(0, args.num_layers, bundle)
    pp2_s0 = classify_pp_stage(0, args.pp_cut, bundle)
    pp2_s1 = classify_pp_stage(args.pp_cut, args.num_layers, bundle)

    core_targets = sorted(
        {t for ll in bundle.core_lora.values() for t in ll.target_names()}
    )
    coda_targets = sorted(
        {t for ll in bundle.coda_lora.values() for t in ll.target_names()}
    )
    print(f"path = {str(Path(args.path).resolve())!r}")
    print(
        f"core = [{bundle.core_start}, {bundle.core_end}), coda_end = {bundle.coda_end}, "
        f"passes = {bundle.passes}, hidden = {bundle.hidden_size}, hc_mult = {bundle.hc_mult}"
    )
    print(
        f"entry_rank = {bundle.entry_rank}, lora_rank = {bundle.lora_rank}, "
        f"lora_scale = {bundle.lora_scale}, control = {bundle.control}"
    )
    print(
        f"core_lora: {len(bundle.core_lora)} layers {sorted(bundle.core_lora)}, targets {core_targets}"
    )
    print(
        f"coda_lora: {len(bundle.coda_lora)} layers {sorted(bundle.coda_lora)}, targets {coda_targets}"
    )
    print(f"pp1 [0, {args.num_layers}): {pp1_role}")
    print(
        f"pp2 [0, {args.pp_cut}) -> {pp2_s0}, [{args.pp_cut}, {args.num_layers}) -> {pp2_s1}"
    )


if __name__ == "__main__":
    main()
