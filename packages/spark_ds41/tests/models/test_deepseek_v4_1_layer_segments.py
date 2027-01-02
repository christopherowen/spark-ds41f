# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepSeek-V4.1 layer-boundary prefill preemption."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spark_ds41 import cluster_features
from spark_ds41.model import model as native
from spark_ds41.model import sp_prefill
from spark_ds41.model import vl_model


# ---------------------------------------------------------------------------
# 1. PrefillLayerSegmentsConfig parsing & strict validation
# ---------------------------------------------------------------------------


def test_prefill_layer_segments_config_defaults_and_valid_parsing():
    default_cfg = cluster_features.PrefillLayerSegmentsConfig()
    assert default_cfg.min_tokens == 4096
    assert default_cfg.boundaries == (2, 5, 8, 11, 14, 17, 20)

    assert cluster_features.get_prefill_layer_segments_config(
        SimpleNamespace(additional_config={})
    ) == default_cfg
    assert cluster_features.get_prefill_layer_segments_config(
        SimpleNamespace(additional_config={"scheduler": {}})
    ) == default_cfg
    assert cluster_features.get_prefill_layer_segments_config(
        SimpleNamespace(
            additional_config={"scheduler": {"prefill_layer_segments": None}}
        )
    ) == default_cfg

    custom = cluster_features.get_prefill_layer_segments_config(
        SimpleNamespace(
            additional_config={
                "scheduler": {
                    "prefill_layer_segments": {
                        "enabled": True,
                        "min_tokens": 2048,
                        "boundaries": [2, 8, 14, 20],
                        "max_interleave_steps": 1,
                    }
                }
            }
        )
    )
    assert custom == cluster_features.PrefillLayerSegmentsConfig(
        min_tokens=2048,
        boundaries=(2, 8, 14, 20),
    )
    with pytest.raises(AttributeError):
        custom.min_tokens = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "additional_config",
    [
        {"scheduler": "not-a-dict"},
        {"scheduler": {"prefill_layer_segments": "bad"}},
        {"scheduler": {"prefill_layer_segments": [2, 8]}},
        {"scheduler": {"prefill_layer_segments": {"unknown_key": 1}}},
        {"scheduler": {"prefill_layer_segments": {"min_tokens": 0}}},
        {"scheduler": {"prefill_layer_segments": {"min_tokens": -128}}},
        {"scheduler": {"prefill_layer_segments": {"min_tokens": True}}},
        {"scheduler": {"prefill_layer_segments": {"min_tokens": 4096.0}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": []}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": "2,8,14,20"}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": [0, 8, 14]}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": [-2, 8]}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": [2, 2, 14]}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": [8, 2, 14]}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": [True, 8]}}},
        {"scheduler": {"prefill_layer_segments": {"boundaries": [2.0, 8]}}},
    ],
)
def test_prefill_layer_segments_config_fail_closed_validation(additional_config):
    cfg = SimpleNamespace(additional_config=additional_config)
    with pytest.raises(ValueError):
        cluster_features.get_prefill_layer_segments_config(cfg)


# ---------------------------------------------------------------------------
# Shared synthetic 40-layer model harness (CPU & CUDA runnable)
# ---------------------------------------------------------------------------


def _gather(source: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    result = source[indices.clamp_min(0)].clone()
    result[indices < 0] = 0
    return result


def _scatter(
    source: torch.Tensor, indices: torch.Tensor, full_rows: int
) -> torch.Tensor:
    result = source.new_zeros((full_rows, *source.shape[1:]))
    valid = indices >= 0
    result[indices[valid]] = source[valid]
    return result


@dataclass(frozen=True)
class _StubRankOrderParts:
    packed: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return self.packed.shape[1:]

    @property
    def device(self) -> torch.device:
        return self.packed.device

    @property
    def dtype(self) -> torch.dtype:
        return self.packed.dtype

    def sum(self) -> torch.Tensor:
        return self.packed.float().sum(dim=0).to(self.packed.dtype)


def _materialize_parts(x):
    return x.sum() if isinstance(x, _StubRankOrderParts) else x


class _SyntheticMHC:
    """Deterministic lagged-mHC stand-in preserving exact bit-level algebra."""

    supports_async_sinkhorn = False
    supports_fused_aux = True

    def __init__(self, hidden_size: int, hc_mult: int = 4):
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult

    def _fold(self, x, residual, post_mix, res_mix):
        x_val = _materialize_parts(x)
        # residual: [T, M, H], res_mix: [T, M, M], post_mix: [T, M], x_val: [T, H]
        mixed = torch.einsum("tmn,tmh->tnh", res_mix.float(), residual.float())
        out = mixed + post_mix.float()[:, :, None] * x_val.float()[:, None, :]
        return out.to(residual.dtype)

    def post(self, x, residual, post_mix, res_mix):
        return self._fold(x, residual, post_mix, res_mix)

    def collapse(self, state, pre=None, columns=None, column=-1, out=None):
        if columns is not None and column >= 0:
            columns.copy_(state[:, :, column].float())
        if pre is None:
            res = state.float().mean(dim=1).to(state.dtype)
        else:
            res = (state.float() * pre.float()[:, :, None]).sum(dim=1).to(state.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def post_collapse(self, x, residual, post_mix, res_mix, pre=None, out=None):
        folded = self._fold(x, residual, post_mix, res_mix)
        return self.collapse(folded, pre, out=out)

    def pre(
        self,
        residual,
        fn,
        scale,
        base,
        norm,
        pre,
        *,
        previous_output=None,
        previous_post=None,
        previous_comb=None,
        aux_out=None,
        write_bf16=True,
    ):
        del fn, scale, base, write_bf16
        if previous_output is not None:
            residual = self._fold(
                previous_output, residual, previous_post, previous_comb
            )
            if aux_out is not None:
                aux_out.copy_(residual.float().mean(dim=1).to(residual.dtype))
        elif residual.ndim == 2:
            residual = residual[:, None, :].expand(-1, self.hc_mult, -1).contiguous()
        rows = residual.shape[0]
        device = residual.device
        if pre is None:
            pre = torch.full(
                (rows, self.hc_mult), 1.0 / self.hc_mult, dtype=torch.float32, device=device
            )
        y = (residual.float() * pre.float()[:, :, None]).sum(dim=1)
        y = (y * norm.float()).to(residual.dtype)
        post_mix = torch.sigmoid(
            residual.float().mean(dim=-1) * 0.25 + 0.1
        ).to(torch.float32)
        eye = torch.eye(self.hc_mult, dtype=torch.float32, device=device).unsqueeze(0)
        res_mix = eye.expand(rows, self.hc_mult, self.hc_mult).contiguous()
        pre_out = torch.softmax(
            residual.float().mean(dim=-1) * 0.1, dim=-1
        ).to(torch.float32)
        return residual, post_mix, res_mix, y, pre_out, None

    def post_pre(
        self,
        x,
        residual,
        post_mix,
        res_mix,
        fn,
        scale,
        base,
        norm,
        pre,
        *,
        aux_out=None,
        write_bf16=True,
    ):
        return self.pre(
            residual,
            fn,
            scale,
            base,
            norm,
            pre,
            previous_output=x,
            previous_post=post_mix,
            previous_comb=res_mix,
            aux_out=aux_out,
            write_bf16=write_bf16,
        )

    @staticmethod
    def cast_rows(rows):
        return None


class _SharedScratchBuffers:
    """Simulates moe_output_buffer + unreduced SP exchange buffer overwritten by decodes."""

    def __init__(self, max_rows: int, hidden: int, world: int, dtype, device):
        self.moe_output_buffer = torch.zeros(
            (max_rows, hidden), dtype=dtype, device=device
        )
        self.sp_parts_buffer = torch.zeros(
            (world, max_rows, hidden), dtype=dtype, device=device
        )

    def clobber(self, fill_value: float = -77.5) -> None:
        self.moe_output_buffer.fill_(fill_value)
        self.sp_parts_buffer.fill_(fill_value)


class _SyntheticDiskEngram(nn.Module):
    """Disk-backed Engram stand-in with strict FIFO stage/gather tracking."""

    supports_fused_post = True

    def __init__(self, layer_id: int, layer_hash_index: int, max_tokens: int, device):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layer_hash_index
        self.stage_events: list[tuple[int, int, object]] = []
        self.gather_events: list[tuple[int, int]] = []
        self.fifo: list[tuple[int, torch.Tensor]] = []
        self.embed_tokens = SimpleNamespace(
            table_memory="disk",
            hashes=None,
            num_tokens=None,
        )
        self.staged_rows = torch.zeros((max_tokens, 24), dtype=torch.float32, device=device)
        self._disk_prepared = False
        self._disk_prepared_tokens = 0

    def stage_rows(self, tokens: int, stream, early=None):
        del stream
        hashes = self.embed_tokens.hashes
        assert hashes is not None
        snapshot = hashes[:tokens].clone()
        self.fifo.append((tokens, snapshot))
        self.stage_events.append((self.layer_id, tokens, early))
        self._disk_prepared = True
        self._disk_prepared_tokens = tokens

    def forward(
        self,
        hidden_states,
        hash_ids,
        token_mask=None,
        sp_rows=None,
        *,
        previous_output=None,
        post_mix=None,
        res_mix=None,
    ):
        num_tokens = hash_ids.shape[0]
        if not self.fifo:
            raise RuntimeError(
                f"Engram layer {self.layer_id} gather underflow: nothing staged!"
            )
        staged_tokens, staged_hashes = self.fifo.pop(0)
        assert staged_tokens == num_tokens, (
            f"Engram layer {self.layer_id} FIFO mismatch: staged {staged_tokens}, "
            f"forward saw {num_tokens}"
        )
        assert torch.equal(staged_hashes, hash_ids), (
            f"Engram layer {self.layer_id} hash mismatch between staged and forward"
        )
        self.gather_events.append((self.layer_id, num_tokens))
        # Fold previous_output if fused post was requested, then add hash-derived delta.
        state = hidden_states
        if previous_output is not None:
            prev_val = _materialize_parts(previous_output)
            mixed = torch.einsum("tmn,tmh->tnh", res_mix.float(), state.float())
            state = (
                mixed + post_mix.float()[:, :, None] * prev_val.float()[:, None, :]
            ).to(state.dtype)
        row_hashes = hash_ids
        if sp_rows is not None:
            row_hashes = sp_rows.local_slice(hash_ids)
        delta = (row_hashes.float().mean(dim=-1) * 0.001).to(state.dtype)
        return state + delta[:, None, None]


class _SyntheticResidentEngram(nn.Module):
    """In-memory Engram stand-in: like the lookup kernel, rows past the count are zero."""

    supports_fused_post = False

    def __init__(self, layer_id: int, layer_hash_index: int, max_tokens: int, device):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layer_hash_index
        self.embed_tokens = SimpleNamespace(
            table_memory="device",
            hashes=None,
            num_tokens=None,
        )
        self.staged_rows = torch.zeros((max_tokens, 24), dtype=torch.float32, device=device)
        self.lookups: list[tuple[int, int]] = []

    def prepare_embeddings(self, hash_ids):
        rows = hash_ids.shape[0]
        # The planes are shared, so the lookup trusts the shared count as it stands.
        assert hash_ids.data_ptr() == self.embed_tokens.hashes.data_ptr()
        count = int(self.embed_tokens.num_tokens[0])
        self.lookups.append((rows, count))
        live = torch.arange(rows, device=hash_ids.device)[:, None] < count
        self.staged_rows[:rows].copy_(torch.where(live, hash_ids.float() * 0.001, 0.0))

    def forward(self, hidden_states, hash_ids, token_mask=None, sp_rows=None):
        del token_mask
        rows = self.staged_rows[: hash_ids.shape[0]]
        if sp_rows is not None:
            rows = sp_rows.local_slice(rows)
        delta = rows.mean(dim=-1).to(hidden_states.dtype)
        return hidden_states + delta[:, None, None]


class _SyntheticAttention(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        ced_decoder_start: int,
        shared_kv: dict,
        exec_log: list,
        scratch: _SharedScratchBuffers,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ced_decoder_start = ced_decoder_start
        self.shared_kv = shared_kv
        self.exec_log = exec_log
        self.scratch = scratch
        self.compressor = None
        self.indexer = None
        self.fused_wqa_wkv = SimpleNamespace(tilelang_mxfp8_input=False)

    def ced_sp_saves_bytes(self, sp_rows, replay_rows, hc_mult):
        del hc_mult
        return replay_rows * sp_rows.world_size < sp_rows.num_tokens

    def prepare_global_kv(self, positions, hidden, *, sp_rows=None):
        if sp_rows is not None:
            hidden = sp_rows.gather(hidden)
        self.shared_kv["global"] = (
            hidden.float().mean(dim=0) + positions.float().mean() * 0.001
        ).to(hidden.dtype)
        self.shared_kv["global_rows"] = hidden.shape[0]
        self.exec_log.append(("prepare_global_kv", self.layer_idx, hidden.shape[0]))

    def forward(self, positions, hidden, scaling):
        del scaling
        sp = sp_prefill.current()
        self.exec_log.append(("attn", self.layer_idx, hidden.shape[0]))
        if self.layer_idx == self.ced_decoder_start and "global" not in self.shared_kv:
            self.prepare_global_kv(positions, hidden, sp_rows=sp)
        if sp is not None:
            pos_local = sp.local_slice(positions)
            val = (
                hidden.float() * 0.75
                + (self.layer_idx + 1) * 0.05
                + pos_local[:, None].float() * 0.002
            ).to(hidden.dtype)
            if sp.unreduced:
                world = sp.world_size
                buf = self.scratch.sp_parts_buffer[:world, : val.shape[0]]
                for r in range(world):
                    buf[r].copy_(
                        (val.float() * ((r + 1) / (world * (world + 1) / 2))).to(
                            val.dtype
                        )
                    )
                return buf
            return val
        val = (
            hidden.float() * 0.75
            + (self.layer_idx + 1) * 0.05
            + positions[:, None].float() * 0.002
        ).to(hidden.dtype)
        if self.layer_idx >= self.ced_decoder_start and "global" in self.shared_kv:
            val = val + self.shared_kv["global"]
        return val


class _SyntheticFFN(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        exec_log: list,
        scratch: _SharedScratchBuffers,
        *,
        use_shared_buffers: bool = True,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.exec_log = exec_log
        self.scratch = scratch
        self.use_shared_buffers = use_shared_buffers
        self.experts = SimpleNamespace(
            router=SimpleNamespace(
                route_local=lambda x, layout, *, input_ids=None: (
                    torch.ones((x.shape[0], 1), dtype=torch.float32, device=x.device),
                    torch.zeros((x.shape[0], 1), dtype=torch.int64, device=x.device),
                )
            )
        )

    def forward(self, hidden, input_ids, *, reduce_scatter_rows=None):
        del reduce_scatter_rows
        sp = sp_prefill.current()
        self.exec_log.append(("ffn", self.layer_idx, hidden.shape[0]))
        if sp is not None:
            ids_local = sp.local_slice(input_ids)
            out = (
                hidden.float() * 0.5
                + ids_local[:, None].float() * 0.003
                + (self.layer_idx + 1) * 0.01
            ).to(hidden.dtype)
            if sp.unreduced:
                world = sp.world_size
                if self.use_shared_buffers:
                    buf = self.scratch.sp_parts_buffer[:world, : out.shape[0]]
                else:
                    buf = torch.empty(
                        (world, out.shape[0], out.shape[1]),
                        dtype=out.dtype,
                        device=out.device,
                    )
                for r in range(world):
                    buf[r].copy_(
                        (out.float() * ((r + 1) / (world * (world + 1) / 2))).to(
                            out.dtype
                        )
                    )
                return buf
            if self.use_shared_buffers:
                view = self.scratch.moe_output_buffer[: out.shape[0]]
                view.copy_(out)
                return view
            return out
        out = (
            hidden.float() * 0.5
            + input_ids[:, None].float() * 0.003
            + (self.layer_idx + 1) * 0.01
        ).to(hidden.dtype)
        if self.use_shared_buffers:
            # Return a view of the shared moe_output_buffer so any decode clobbers it!
            view = self.scratch.moe_output_buffer[: out.shape[0]]
            view.copy_(out)
            return view
        return out


class _SyntheticDecoderLayer(nn.Module):
    forward = native.DeepseekV4DecoderLayer.forward

    def __init__(
        self,
        layer_idx: int,
        hidden_size: int,
        ced_decoder_start: int,
        shared_kv: dict,
        exec_log: list,
        scratch: _SharedScratchBuffers,
        *,
        dtype,
        device,
        engram: _SyntheticDiskEngram | None = None,
        use_shared_ffn_buffers: bool = True,
    ):
        super().__init__()
        self.engram = engram
        self.hc_mult = 4
        self.mhc = _SyntheticMHC(hidden_size, hc_mult=4)
        self.attn = _SyntheticAttention(
            layer_idx, ced_decoder_start, shared_kv, exec_log, scratch
        )
        self.ffn = _SyntheticFFN(
            layer_idx,
            exec_log,
            scratch,
            use_shared_buffers=use_shared_ffn_buffers,
        )
        for name in (
            "hc_attn_fn_broadcast",
            "hc_attn_fn",
            "hc_attn_scale",
            "hc_attn_base",
            "hc_ffn_fn",
            "hc_ffn_scale",
            "hc_ffn_base",
        ):
            setattr(self, name, torch.ones(1, dtype=torch.float32, device=device))
        self.attn_norm = SimpleNamespace(
            weight=torch.ones(hidden_size, dtype=dtype, device=device)
        )
        self.ffn_norm = SimpleNamespace(
            weight=torch.ones(hidden_size, dtype=dtype, device=device)
        )


class _SyntheticEngramHash:
    def __init__(self, max_tokens: int, device):
        self.num_tokens = torch.zeros((1,), dtype=torch.int32, device=device)
        self.run_calls: list[int] = []

    def run_native(self, input_ids, query_start_loc, lookback_token_ids, out):
        del query_start_loc, lookback_token_ids
        tokens = input_ids.shape[0]
        self.run_calls.append(tokens)
        self.num_tokens.fill_(tokens)
        cols = torch.arange(24, dtype=torch.int64, device=input_ids.device)
        base = input_ids.to(torch.int64)[:, None] * 31 + cols[None, :]
        out[:tokens, 0, :].copy_(base + 101)
        out[:tokens, 1, :].copy_(base + 1409)


class _SyntheticGLP:
    def __init__(self, max_tokens: int, layers: tuple[int, ...], device):
        self.layers = layers
        self.rows = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.step_active = False

    def step_rows(self, num_tokens: int) -> torch.Tensor:
        return self.rows[:num_tokens]

    def steer_attn(self, layer_idx, x, steer_rows):
        if not self.step_active or layer_idx not in self.layers or steer_rows is None:
            return
        if isinstance(x, _StubRankOrderParts):
            mask = steer_rows.bool()[None, :, None]
            x.packed.copy_(torch.where(mask, x.packed * 0.99, x.packed))
        else:
            mask = steer_rows.bool()[:, None]
            x.copy_(torch.where(mask, x * 0.99, x))

    def steer(self, layer_idx, hidden_states, residual, post_mix, res_mix, steer_rows):
        del hidden_states, post_mix, res_mix
        if not self.step_active or layer_idx not in self.layers or steer_rows is None:
            return
        mask = steer_rows.bool()[:, None, None]
        residual.copy_(torch.where(mask, residual * 0.98, residual))


def _build_synthetic_model(
    monkeypatch,
    *,
    num_layers: int = 40,
    hidden_size: int = 16,
    max_tokens: int = 64,
    ced_decoder_start: int = 20,
    aux_layers: tuple[int, ...] = (36, 37, 38),
    with_engram: bool = True,
    resident_engram: bool = False,
    with_sink: bool = True,
    with_glp: bool = False,
    sp_min_rows: int = 0,
    sp_world_size: int = 1,
    sp_rank: int = 0,
    sp_unreduced: bool = False,
    use_shared_ffn_buffers: bool = True,
    dtype=torch.float32,
    device=torch.device("cpu"),
):
    monkeypatch.setattr(native, "get_tensor_model_parallel_world_size", lambda: sp_world_size)
    monkeypatch.setattr(native, "get_tensor_model_parallel_rank", lambda: sp_rank)
    monkeypatch.setattr(native, "gather_rows", _gather)
    monkeypatch.setattr(native, "scatter_rows", _scatter)
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)

    if sp_min_rows > 0:
        # Simulate local rank-order SP collectives on a single process.
        def _fake_gather(self, x):
            x = _materialize_parts(x)
            # Replicate/tile local rows across world for deterministic single-process test.
            full = torch.cat([x for _ in range(self.world_size)], dim=0)
            return full[: self.num_tokens]

        monkeypatch.setattr(sp_prefill.SPRows, "gather", _fake_gather)
        monkeypatch.setattr(
            sp_prefill,
            "unreduced_parts",
            lambda packed, addend=None: _StubRankOrderParts(packed),
        )
        monkeypatch.setattr(
            native.kernels,
            "sp_moe_inputs",
            lambda sp_rows, x, x_q, ffn, input_ids: _null_ctx(x),
        )

    scratch = _SharedScratchBuffers(max_tokens, hidden_size, max(sp_world_size, 2), dtype, device)
    workspace_mgr = SimpleNamespace(
        _current_workspaces=[scratch.sp_parts_buffer],
        _moe_output_buffers=[scratch.moe_output_buffer],
    )
    monkeypatch.setattr(native, "current_workspace_manager", lambda: workspace_mgr)
    shared_kv: dict = {}
    exec_log: list = []

    planes = torch.full((2, max_tokens, 24), -1, dtype=torch.int64, device=device)
    engram_hash = _SyntheticEngramHash(max_tokens, device) if with_engram else None
    engram_by_layer: dict[int, _SyntheticDiskEngram] = {}
    layers = nn.ModuleList()
    for idx in range(num_layers):
        engram = None
        if with_engram and idx in (1, 14):
            h_idx = 0 if idx == 1 else 1
            engram_cls = (
                _SyntheticResidentEngram if resident_engram else _SyntheticDiskEngram
            )
            engram = engram_cls(idx, h_idx, max_tokens, device)
            engram.embed_tokens.hashes = planes[h_idx]
            engram.embed_tokens.num_tokens = engram_hash.num_tokens
            engram_by_layer[idx] = engram
        layers.append(
            _SyntheticDecoderLayer(
                idx,
                hidden_size,
                ced_decoder_start,
                shared_kv,
                exec_log,
                scratch,
                dtype=dtype,
                device=device,
                engram=engram,
                use_shared_ffn_buffers=use_shared_ffn_buffers,
            )
        )

    embed_calls: list[int] = []
    norm_calls: list[int] = []
    embed_table = torch.linspace(
        -0.5, 0.5, 256 * hidden_size, dtype=torch.float32, device=device
    ).reshape(256, hidden_size).to(dtype)

    def _embed(ids: torch.Tensor) -> torch.Tensor:
        embed_calls.append(int(ids.shape[0]))
        return embed_table[ids.long() % 256].clone()

    def _embed_rs(ids: torch.Tensor, padded_rows: int) -> torch.Tensor:
        del padded_rows
        embed_calls.append(int(ids.shape[0]))
        full = embed_table[ids.long() % 256]
        sp = sp_prefill.plan_rows(
            ids.shape[0], sp_min_rows, sp_world_size, sp_rank, unreduced=sp_unreduced
        )
        assert sp is not None
        return sp.local_slice(full).clone()

    def _norm(h: torch.Tensor, out=None) -> torch.Tensor:
        norm_calls.append(int(h.shape[0]))
        res = (h.float() * 1.05).to(h.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    model = native.DeepseekV4Model.__new__(native.DeepseekV4Model)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers)
    model.hc_mult = 4
    model.rms_norm_eps = 1e-6
    model.start_layer = 0
    model.end_layer = num_layers
    model.ced_decoder_start = ced_decoder_start
    model.layers = layers
    model.prefill_sp_min_rows = sp_min_rows
    model.prefill_sp_unreduced = sp_unreduced
    model.disk_engram = with_engram and not resident_engram
    model.engram_hash = engram_hash
    model.prepared_engram_hashes = planes.permute(1, 0, 2)
    model.embed_input_ids = _embed
    model.embed_tokens = SimpleNamespace(forward_reduce_scatter=_embed_rs)
    model.aux_hidden_state_layers = aux_layers
    model._sink_column = 3 if with_sink else -1
    model._sink_columns = (
        torch.zeros((max_tokens, 4), dtype=torch.float32, device=device)
        if with_sink
        else None
    )
    model._graph_out = lambda index, rows: None
    model._ced_encoder_only = False
    model._ced_boundary_event = None
    model._ced_boundary_sync_min_tokens = 0
    model._pending_engram_stage = None
    model._pending_engram_prefetch = None
    model._active_prefill_segment = None
    model._paused_prefill_carry = None
    model._staged_engram_layers_for_step = None
    model._deferred_engram_early = {}
    model._encoder_only_zeros = None
    model._max_num_batched_tokens = max_tokens
    model._l2pf_ready = True
    model.glp = _SyntheticGLP(max_tokens, (1, 14, 20, 39), device) if with_glp else None
    model.lora_runtime = None
    model.norm = _norm

    return SimpleNamespace(
        model=model,
        scratch=scratch,
        shared_kv=shared_kv,
        exec_log=exec_log,
        embed_calls=embed_calls,
        norm_calls=norm_calls,
        engram_by_layer=engram_by_layer,
    )


class _null_ctx:
    def __init__(self, val):
        self.val = val

    def __enter__(self):
        return self.val

    def __exit__(self, *args):
        return False


def _run_intervening_decode(harness, decode_tokens: int = 4, *, clobber_val: float = -99.25):
    """Run a realistic full [0, 40) decode step that overwrites every shared buffer."""
    model = harness.model
    device = model.prepared_engram_hashes.device
    dec_ids = torch.arange(200, 200 + decode_tokens, dtype=torch.int32, device=device)
    dec_pos = torch.arange(500, 500 + decode_tokens, dtype=torch.int64, device=device)
    dec_qsl = torch.tensor([0, decode_tokens], dtype=torch.int32, device=device)
    dec_lb = torch.full((1, 3), -1, dtype=torch.int32, device=device)
    model._ced_encoder_only = False
    if model.glp is not None:
        model.glp.rows[:decode_tokens].zero_()
        model.glp.step_active = False
    if model.disk_engram:
        model.prepare_disk_engram(dec_ids, dec_qsl, dec_lb, early=None)
    saved_kv = dict(harness.shared_kv)
    model(dec_ids, dec_pos, None)
    # Restore prefill's KV cache entry (in real vLLM each request has separate KV blocks).
    harness.shared_kv.clear()
    harness.shared_kv.update(saved_kv)
    # Aggressively clobber shared scratch buffers & engram hashes after decode!
    harness.scratch.clobber(clobber_val)
    model.prepared_engram_hashes.fill_(-999)
    for e in harness.engram_by_layer.values():
        e.staged_rows.fill_(clobber_val)


# ---------------------------------------------------------------------------
# 2. 0-ULP bit-for-bit identity across 5 segments with intervening decodes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compact", [False, True])
def test_five_segment_forward_bit_identical_with_intervening_decodes_and_buffer_clobber(
    monkeypatch, compact
):
    reset_l2_calls: list[int] = []
    monkeypatch.setattr(
        native.l2_prefetch,
        "maybe_reset_persisting_l2",
        lambda n: reset_l2_calls.append(int(n)) or False,
    )

    tokens = 12
    ids = torch.arange(10, 10 + tokens, dtype=torch.int32)
    positions = torch.arange(100, 100 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)
    ced_indices = torch.tensor([2, 5, 9, 11, -1, -1], dtype=torch.int64) if compact else None

    # Reference unsplit [0, 40) forward.
    ref_h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=True, with_glp=True)
    ref_h.model.glp.rows[:tokens].copy_(torch.tensor([i % 2 for i in range(tokens)], dtype=torch.int32))
    ref_h.model.glp.step_active = True
    ref_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    ref_out, ref_aux = ref_h.model(ids, positions, None, ced_indices=ced_indices)
    ref_sink = ref_h.model._sink_columns[:tokens].clone()

    # Segmented 5-step forward: [0, 2), [2, 8), [8, 14), [14, 20), [20, 40).
    seg_h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=True, with_glp=True)
    seg_h.model.glp.rows[:tokens].copy_(torch.tensor([i % 2 for i in range(tokens)], dtype=torch.int32))
    seg_h.model.glp.step_active = True
    segments = [
        ((0, 2), False),
        ((2, 8), False),
        ((8, 14), False),
        ((14, 20), False),
        ((20, 40), True),
    ]
    reset_l2_calls.clear()
    seg_out = None
    seg_aux = None
    for step_idx, (bounds, is_final) in enumerate(segments):
        norm_before = len(seg_h.norm_calls)
        sink_sentinel = None
        if not is_final:
            sink_sentinel = seg_h.model._sink_columns[:tokens].clone()
        seg_h.model.set_prefill_layer_segment("req-prefill-1", bounds, is_final=is_final)
        seg_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        out, aux = seg_h.model(ids, positions, None, ced_indices=ced_indices)
        if not is_final:
            assert seg_h.model.has_paused_prefill() is True
            assert out.shape == (tokens, 16)
            assert len(aux) == 3
            assert len(seg_h.norm_calls) == norm_before
            assert sink_sentinel is not None
            assert torch.equal(seg_h.model._sink_columns[:tokens], sink_sentinel)
            # Intervening decode overwrites moe_output_buffer, engram hashes, glp.rows!
            _run_intervening_decode(seg_h, decode_tokens=4, clobber_val=-(step_idx + 1) * 13.5)
        else:
            seg_out, seg_aux = out, aux
            assert len(seg_h.norm_calls) == norm_before + 1
            assert seg_h.model.has_paused_prefill() is False

    assert seg_out is not None and seg_aux is not None
    # Embed ran once for the prefill (segment [0, 2)) + 4 intervening decodes.
    assert seg_h.embed_calls == [tokens, 4, 4, 4, 4]
    # maybe_reset_persisting_l2 called on all 5 prefill segments (+ 4 decodes).
    assert reset_l2_calls.count(tokens) >= 5
    # 0-ULP bit-for-bit equality on output, every aux hidden state, and sink columns!
    assert torch.equal(seg_out, ref_out)
    for actual, expected in zip(seg_aux, ref_aux, strict=True):
        assert torch.equal(actual, expected)
    assert torch.equal(seg_h.model._sink_columns[:tokens], ref_sink)
    # Every disk Engram FIFO is completely drained (zero leaked entries).
    for e in seg_h.engram_by_layer.values():
        assert e.fifo == []


def test_resident_engram_rows_survive_a_decode_between_segments(monkeypatch):
    """Resuming at layer 14 looks up every prefill row, not the decode step's count."""
    # The query starts come from the forward context, which this harness has none of;
    # the synthetic hash ignores them.
    monkeypatch.setattr(
        native, "_resolve_engram_query_start_loc", lambda *_args: (None, None)
    )
    tokens = 12
    ids = torch.arange(10, 10 + tokens, dtype=torch.int32)
    positions = torch.arange(100, 100 + tokens, dtype=torch.int64)

    def build():
        return _build_synthetic_model(
            monkeypatch, with_engram=True, resident_engram=True, with_sink=False
        )

    ref_h = build()
    ref_out, ref_aux = ref_h.model(ids, positions, None)
    ref_rows = ref_h.engram_by_layer[14].staged_rows[:tokens].clone()
    assert bool((ref_rows != 0).all())

    seg_h = build()
    layer_14 = seg_h.engram_by_layer[14]
    seg_out = seg_aux = None
    for bounds, is_final in (((0, 14), False), ((14, 20), False), ((20, 40), True)):
        seg_h.model.set_prefill_layer_segment("req-resident", bounds, is_final=is_final)
        seg_out, seg_aux = seg_h.model(ids, positions, None)
        if bounds[0] == 14:
            assert layer_14.lookups[-1] == (tokens, tokens)
            assert torch.equal(layer_14.staged_rows[:tokens], ref_rows)
        if not is_final:
            _run_intervening_decode(seg_h, decode_tokens=4)
            assert int(seg_h.model.engram_hash.num_tokens[0]) == 4

    assert torch.equal(seg_out, ref_out)
    for actual, expected in zip(seg_aux, ref_aux, strict=True):
        assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------
# 3. RankOrderParts (sp.unreduced) carry save/restore bit-identity
# ---------------------------------------------------------------------------


def test_rank_order_parts_unreduced_sp_carry_bit_identity(monkeypatch):
    tokens = 12
    ids = torch.arange(20, 20 + tokens, dtype=torch.int32)
    positions = torch.arange(200, 200 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)

    ref_h = _build_synthetic_model(
        monkeypatch,
        with_engram=True,
        with_sink=True,
        sp_min_rows=8,
        sp_world_size=4,
        sp_rank=1,
        sp_unreduced=True,
    )
    ref_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    ref_out, ref_aux = ref_h.model(ids, positions, None)
    ref_sink = ref_h.model._sink_columns[:tokens].clone()

    seg_h = _build_synthetic_model(
        monkeypatch,
        with_engram=True,
        with_sink=True,
        sp_min_rows=8,
        sp_world_size=4,
        sp_rank=1,
        sp_unreduced=True,
    )
    segments = [
        ((0, 2), False),
        ((2, 8), False),
        ((8, 14), False),
        ((14, 20), False),
        ((20, 40), True),
    ]
    seg_out = None
    seg_aux = None
    for bounds, is_final in segments:
        seg_h.model.set_prefill_layer_segment("req-sp-1", bounds, is_final=is_final)
        seg_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        out, aux = seg_h.model(ids, positions, None)
        if not is_final:
            carry = seg_h.model._paused_prefill_carry
            assert carry is not None
            assert carry.is_unreduced_parts is True
            assert carry.parts_cls is _StubRankOrderParts
            assert carry.sp_rows is not None
            assert carry.sp_rows.unreduced is True
            # Verify carry was cloned out of shared sp_parts_buffer.
            assert carry.hidden_states.data_ptr() != seg_h.scratch.sp_parts_buffer.data_ptr()
            _run_intervening_decode(seg_h, decode_tokens=4, clobber_val=float("nan"))
        else:
            seg_out, seg_aux = out, aux

    assert seg_out is not None and seg_aux is not None
    assert torch.equal(seg_out, ref_out)
    for actual, expected in zip(seg_aux, ref_aux, strict=True):
        assert torch.equal(actual, expected)
    assert torch.equal(seg_h.model._sink_columns[:tokens], ref_sink)


# ---------------------------------------------------------------------------
# 4. encoder_only coalesced 4-segment [0, 2)..[14, 21) and 5-segment early exit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "segments",
    [
        # Coalesced 4-segment encoder_only path ([20, 21) folded into [14, 21)).
        [
            ((0, 2), False),
            ((2, 8), False),
            ((8, 14), False),
            ((14, 21), True),
        ],
        # Legacy explicit 5-segment encoder_only path.
        [
            ((0, 2), False),
            ((2, 8), False),
            ((8, 14), False),
            ((14, 20), False),
            ((20, 21), True),
        ],
    ],
)
def test_encoder_only_segment_early_exit(monkeypatch, segments):
    tokens = 12
    ids = torch.arange(30, 30 + tokens, dtype=torch.int32)
    positions = torch.arange(300, 300 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)
    ced_indices = torch.tensor([0, 1], dtype=torch.int64)

    # Reference unsplit encoder_only run.
    ref_h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
    ref_h.model._ced_encoder_only = True
    ref_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    ref_out, ref_aux = ref_h.model(ids, positions, None, ced_indices=ced_indices)
    ref_global_kv = ref_h.shared_kv["global"].clone()

    seg_h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
    seg_h.model._ced_encoder_only = True
    seg_out = None
    seg_aux = None
    for bounds, is_final in segments:
        seg_h.model.set_prefill_layer_segment("req-enc-1", bounds, is_final=is_final)
        seg_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        out, aux = seg_h.model(ids, positions, None, ced_indices=ced_indices)
        if not is_final:
            assert seg_h.model.has_paused_prefill() is True
            # Intervening decode explicitly resets _ced_encoder_only = False!
            _run_intervening_decode(seg_h, decode_tokens=4)
            assert seg_h.model._ced_encoder_only is False
        else:
            seg_out, seg_aux = out, aux

    assert seg_h.model.has_paused_prefill() is False
    assert seg_out is not None and seg_aux is not None
    assert torch.equal(seg_out, ref_out)
    for actual, expected in zip(seg_aux, ref_aux, strict=True):
        assert torch.equal(actual, expected)
    # Global KV written at L20 must be 0-ULP identical to unsplit!
    assert torch.equal(seg_h.shared_kv["global"], ref_global_kv)
    # L20 ran prepare_global_kv, NOT L20 attn/ffn, and norm ran only for decodes.
    assert seg_h.norm_calls == [4] * (len(segments) - 1)
    for e in seg_h.engram_by_layer.values():
        assert e.fifo == []


@pytest.mark.parametrize("encoder_only", [True, False])
@pytest.mark.parametrize("pauses", range(1, 8))
def test_the_rest_of_a_chunk_in_one_piece_is_bit_identical(
    monkeypatch, encoder_only, pauses
):
    """The scheduler runs what is left of a chunk in one piece once nothing could
    use its pauses, from any of the recipe's boundaries."""
    boundaries = (2, 5, 8, 11, 14, 17, 20)
    if encoder_only and pauses == len(boundaries):
        pytest.skip("an encoder-only chunk has no boundary at 20")
    tokens, end = 12, 21 if encoder_only else 40
    ids = torch.arange(30, 30 + tokens, dtype=torch.int32)
    positions = torch.arange(300, 300 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)
    ced_indices = torch.tensor([0, 1], dtype=torch.int64)

    def build():
        h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
        h.model._ced_encoder_only = encoder_only
        return h

    whole = build()
    whole.model.prepare_disk_engram(ids, qsl, lb, early=None)
    want, want_aux = whole.model(ids, positions, None, ced_indices=ced_indices)

    h = build()
    cuts = (0, *boundaries[:pauses], end)
    for start, stop in zip(cuts, cuts[1:]):
        final = stop == end
        h.model.set_prefill_layer_segment("req", (start, stop), is_final=final)
        h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        got, got_aux = h.model(ids, positions, None, ced_indices=ced_indices)
        if not final:
            _run_intervening_decode(h, decode_tokens=4)

    assert h.model.has_paused_prefill() is False
    assert torch.equal(got, want)
    for actual, expected in zip(got_aux, want_aux, strict=True):
        assert torch.equal(actual, expected)
    assert torch.equal(h.shared_kv["global"], whole.shared_kv["global"])
    for e in h.engram_by_layer.values():
        assert e.fifo == []


# ---------------------------------------------------------------------------
# 5. Engram staging isolation across segments (both call orders)
# ---------------------------------------------------------------------------


def test_engram_staging_isolation_across_segments(monkeypatch):
    tokens = 12
    ids = torch.arange(40, 40 + tokens, dtype=torch.int32)
    positions = torch.arange(400, 400 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)

    early_0 = torch.full((tokens, 24), 7, dtype=torch.int64).numpy()
    early_1_calls = [0]

    def _make_early_1():
        early_1_calls[0] += 1
        return torch.full((tokens, 24), 14, dtype=torch.int64).numpy()

    # Path A: set_prefill_layer_segment BEFORE prepare_disk_engram (normal prepare_inputs flow).
    h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
    l1 = h.engram_by_layer[1]
    l14 = h.engram_by_layer[14]

    # Segment [0, 2): stages ONLY L1, never L14, never evaluates early_1 closure yet.
    h.model.set_prefill_layer_segment("req-eng", (0, 2), is_final=False)
    h.model.prepare_disk_engram(ids, qsl, lb, early=(early_0, _make_early_1))
    assert len(l1.stage_events) == 1
    assert len(l14.stage_events) == 0
    assert early_1_calls[0] == 0
    assert h.model._pending_engram_stage is None
    h.model(ids, positions, None)
    assert len(l1.gather_events) == 1
    assert len(l14.stage_events) == 0
    assert l1.fifo == [] and l14.fifo == []

    # Segment [2, 8): stages NEITHER L1 NOR L14.
    h.model.set_prefill_layer_segment("req-eng", (2, 8), is_final=False)
    h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    assert len(l1.stage_events) == 1 and len(l14.stage_events) == 0
    h.model(ids, positions, None)
    assert len(l1.stage_events) == 1 and len(l14.stage_events) == 0

    # Segment [8, 14): stages NEITHER L1 NOR L14.
    h.model.set_prefill_layer_segment("req-eng", (8, 14), is_final=False)
    h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    assert len(l1.stage_events) == 1 and len(l14.stage_events) == 0
    h.model(ids, positions, None)
    assert len(l1.stage_events) == 1 and len(l14.stage_events) == 0

    # Intervening decode clobbers prepared_engram_hashes before [14, 20).
    _run_intervening_decode(h, decode_tokens=4)
    l1_after_dec = len(l1.stage_events)
    l14_after_dec = len(l14.stage_events)

    # Segment [14, 20): stages ONLY L14 (using saved early_1 closure!), never L1!
    h.model.set_prefill_layer_segment("req-eng", (14, 20), is_final=False)
    h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    assert len(l1.stage_events) == l1_after_dec
    assert len(l14.stage_events) == l14_after_dec + 1
    assert early_1_calls[0] == 1
    assert l14.stage_events[-1][2] is not None
    h.model(ids, positions, None)
    assert l1.fifo == [] and l14.fifo == []

    # Segment [20, 40): stages NEITHER L1 NOR L14.
    h.model.set_prefill_layer_segment("req-eng", (20, 40), is_final=True)
    h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    assert len(l1.stage_events) == l1_after_dec
    assert len(l14.stage_events) == l14_after_dec + 1
    h.model(ids, positions, None)
    assert l1.fifo == [] and l14.fifo == []


def test_engram_deferred_stage_suppressed_and_restored_in_forward(monkeypatch):
    """Even if prepare_disk_engram ran before set_prefill_layer_segment on [0, 2)
    and was skipped on resume segments, forward() suppresses _pending_engram_stage
    on [0, 2) and re-stages ONLY L14 from saved hashes/early on [14, 20)."""
    tokens = 12
    ids = torch.arange(50, 50 + tokens, dtype=torch.int32)
    positions = torch.arange(500, 500 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)

    early_0 = torch.full((tokens, 24), 5, dtype=torch.int64).numpy()
    early_1_calls = [0]

    def _make_early_1():
        early_1_calls[0] += 1
        return torch.full((tokens, 24), 19, dtype=torch.int64).numpy()

    ref_h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
    ref_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    ref_out, _ = ref_h.model(ids, positions, None)

    h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
    l1 = h.engram_by_layer[1]
    l14 = h.engram_by_layer[14]

    # prepare_disk_engram runs BEFORE set_prefill_layer_segment -> sets _pending_engram_stage!
    h.model.prepare_disk_engram(ids, qsl, lb, early=(early_0, _make_early_1))
    assert h.model._pending_engram_stage is not None
    assert len(l1.stage_events) == 1 and len(l14.stage_events) == 0

    h.model.set_prefill_layer_segment("req-def", (0, 2), is_final=False)
    h.model(ids, positions, None)
    assert len(l14.stage_events) == 0
    assert early_1_calls[0] == 0
    assert l1.fifo == [] and l14.fifo == []

    # Skip prepare_disk_engram on resume segments; clobber hashes with decodes!
    for bounds in ((2, 8), (8, 14)):
        _run_intervening_decode(h, decode_tokens=4)
        h.model.set_prefill_layer_segment("req-def", bounds, is_final=False)
        h.model(ids, positions, None)

    _run_intervening_decode(h, decode_tokens=4)
    l1_before = len(l1.stage_events)
    l14_before = len(l14.stage_events)
    h.model.set_prefill_layer_segment("req-def", (14, 20), is_final=False)
    h.model(ids, positions, None)
    assert len(l1.stage_events) == l1_before
    assert len(l14.stage_events) == l14_before + 1
    assert early_1_calls[0] == 1
    assert l1.fifo == [] and l14.fifo == []

    _run_intervening_decode(h, decode_tokens=4)
    h.model.set_prefill_layer_segment("req-def", (20, 40), is_final=True)
    seg_out, _ = h.model(ids, positions, None)
    assert torch.equal(seg_out, ref_out)


# ---------------------------------------------------------------------------
# 5b. Zero-copy carry vs workspace-backed carry cloning
# ---------------------------------------------------------------------------


def test_clone_if_workspace_backed_and_zero_copy_carry(monkeypatch):
    ws_buf = torch.arange(128, dtype=torch.float32)
    moe_buf = torch.arange(64, dtype=torch.float32)
    static_zeros = torch.zeros((16, 16), dtype=torch.float32)
    fake_model = SimpleNamespace(_encoder_only_zeros=static_zeros)
    fake_mgr = SimpleNamespace(
        _current_workspaces=[None, ws_buf],
        _moe_output_buffers={"lane0": moe_buf},
    )
    monkeypatch.setattr(native, "current_workspace_manager", lambda: fake_mgr)

    # Fresh tensor: zero-copy (exact same reference and data_ptr).
    fresh = torch.randn(8, 16, dtype=torch.float32)
    kept = native._clone_if_workspace_backed(fresh, fake_model)
    assert kept is fresh
    assert kept.data_ptr() == fresh.data_ptr()

    # Slice inside _current_workspaces (non-zero offset): cloned and isolated.
    ws_view = ws_buf[16:48].view(4, 8)
    ws_cloned = native._clone_if_workspace_backed(ws_view, fake_model)
    assert ws_cloned is not ws_view
    assert ws_cloned.data_ptr() != ws_view.data_ptr()
    expected_ws = ws_view.clone()
    ws_buf.fill_(-1.0)
    assert torch.equal(ws_cloned, expected_ws)

    # View inside _moe_output_buffers (dict entry): cloned and isolated.
    moe_view = moe_buf[8:24].view(2, 8)
    moe_cloned = native._clone_if_workspace_backed(moe_view, fake_model)
    assert moe_cloned is not moe_view
    assert moe_cloned.data_ptr() != moe_view.data_ptr()
    expected_moe = moe_view.clone()
    moe_buf.fill_(-2.0)
    assert torch.equal(moe_cloned, expected_moe)

    # View inside model._encoder_only_zeros: cloned and isolated.
    zero_view = static_zeros[:4]
    zero_cloned = native._clone_if_workspace_backed(zero_view, fake_model)
    assert zero_cloned is not zero_view
    assert zero_cloned.data_ptr() != zero_view.data_ptr()

    # When WorkspaceManager is uninitialized (AssertionError): fresh tensor kept.
    def _uninit_ws():
        raise AssertionError("workspace manager not initialized")

    monkeypatch.setattr(native, "current_workspace_manager", _uninit_ws)
    assert native._clone_if_workspace_backed(fresh, fake_model) is fresh

    # End-to-end segmented forward with freshly allocated FFN / RankOrderParts
    # tensors keeps carry tensors zero-copy (no clone!) and stays 0-ULP identical.
    tokens = 12
    ids = torch.arange(60, 60 + tokens, dtype=torch.int32)
    positions = torch.arange(600, 600 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)

    ref_h = _build_synthetic_model(
        monkeypatch,
        with_engram=True,
        with_sink=True,
        sp_min_rows=8,
        sp_world_size=4,
        sp_rank=0,
        sp_unreduced=True,
        use_shared_ffn_buffers=False,
    )
    ref_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    ref_out, ref_aux = ref_h.model(ids, positions, None)

    seg_h = _build_synthetic_model(
        monkeypatch,
        with_engram=True,
        with_sink=True,
        sp_min_rows=8,
        sp_world_size=4,
        sp_rank=0,
        sp_unreduced=True,
        use_shared_ffn_buffers=False,
    )
    # Record the exact tensors returned by the last layer of segment [0, 2).
    captured_layer1_outputs: dict[str, int] = {}
    orig_layer1_forward = seg_h.model.layers[1].forward

    def _recording_layer1_forward(*args, **kwargs):
        out = orig_layer1_forward(*args, **kwargs)
        if seg_h.model._active_prefill_segment is not None:
            x_out, res_out, post_out, rmix_out, pre_out = out
            captured_layer1_outputs["hidden"] = (
                x_out.packed.data_ptr()
                if hasattr(x_out, "packed")
                else x_out.data_ptr()
            )
            captured_layer1_outputs["residual"] = res_out.data_ptr()
            captured_layer1_outputs["post_mix"] = post_out.data_ptr()
            captured_layer1_outputs["res_mix"] = rmix_out.data_ptr()
            captured_layer1_outputs["pre_mix"] = pre_out.data_ptr()
        return out

    monkeypatch.setattr(seg_h.model.layers[1], "forward", _recording_layer1_forward)

    segments = [
        ((0, 2), False),
        ((2, 8), False),
        ((8, 14), False),
        ((14, 20), False),
        ((20, 40), True),
    ]
    seg_out = None
    seg_aux = None
    for idx, (bounds, is_final) in enumerate(segments):
        seg_h.model.set_prefill_layer_segment("req-zc", bounds, is_final=is_final)
        seg_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        out, aux = seg_h.model(ids, positions, None)
        if idx == 0:
            carry = seg_h.model._paused_prefill_carry
            assert carry is not None
            assert carry.hidden_states.data_ptr() == captured_layer1_outputs["hidden"]
            assert carry.residual.data_ptr() == captured_layer1_outputs["residual"]
            assert carry.post_mix.data_ptr() == captured_layer1_outputs["post_mix"]
            assert carry.res_mix.data_ptr() == captured_layer1_outputs["res_mix"]
            assert carry.pre_mix.data_ptr() == captured_layer1_outputs["pre_mix"]
        if not is_final:
            _run_intervening_decode(seg_h, decode_tokens=4, clobber_val=-55.5)
        else:
            seg_out, seg_aux = out, aux

    assert seg_out is not None and seg_aux is not None
    assert torch.equal(seg_out, ref_out)
    for actual, expected in zip(seg_aux, ref_aux, strict=True):
        assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------
# 5c. L14 background prefetch on segment 0 + next-chunk prefetch on final segment
# ---------------------------------------------------------------------------


def test_l14_background_prefetch_on_segment_0_and_next_chunk_prefetch_on_final_segment(
    monkeypatch,
):
    from spark_ds41.model.model_state import DeepseekV41ModelState

    class _RecordingDiskRows:
        def __init__(self) -> None:
            self.prefetch_calls: list = []

        def prefetch(self, ids) -> None:
            self.prefetch_calls.append(ids.copy())

    tokens = 12
    ids = torch.arange(70, 70 + tokens, dtype=torch.int32)
    positions = torch.arange(700, 700 + tokens, dtype=torch.int64)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.full((1, 3), -1, dtype=torch.int32)
    ced_indices = torch.tensor([0, 1], dtype=torch.int64)

    early_0 = torch.full((tokens, 24), 11, dtype=torch.int64).numpy()
    early_1 = torch.full((tokens, 24), 22, dtype=torch.int64).numpy()
    early_1_calls = [0]

    def _make_early_1():
        early_1_calls[0] += 1
        return early_1

    h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)
    l1 = h.engram_by_layer[1]
    l14 = h.engram_by_layer[14]
    l1_disk_rows = _RecordingDiskRows()
    l14_disk_rows = _RecordingDiskRows()
    l1.embed_tokens.disk_rows = l1_disk_rows
    l14.embed_tokens.disk_rows = l14_disk_rows

    # Segment 0 [0, 2): stages L1, runs forward, and issues L14 background prefetch
    # ONCE while caching materialized early_1 for [14, 21).
    h.model._ced_encoder_only = True
    h.model.set_prefill_layer_segment("req-pf", (0, 2), is_final=False)
    h.model.prepare_disk_engram(ids, qsl, lb, early=(early_0, _make_early_1))
    assert len(l1.stage_events) == 1
    assert len(l14.stage_events) == 0
    assert l14_disk_rows.prefetch_calls == []
    h.model(ids, positions, None, ced_indices=ced_indices)
    assert len(l14_disk_rows.prefetch_calls) == 1
    assert (l14_disk_rows.prefetch_calls[0] == early_1).all()
    assert early_1_calls == [1]
    assert h.model._paused_prefill_carry is not None
    assert not callable(h.model._paused_prefill_carry.saved_engram_early[14])

    # Intervening decodes + middle segments [2, 8) and [8, 14) do NOT re-prefetch L14.
    for bounds in ((2, 8), (8, 14)):
        _run_intervening_decode(h, decode_tokens=4)
        h.model.set_prefill_layer_segment("req-pf", bounds, is_final=False)
        h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        h.model(ids, positions, None, ced_indices=ced_indices)
        assert len(l14_disk_rows.prefetch_calls) == 1
        assert early_1_calls == [1]

    # Final coalesced encoder_only segment [14, 21): stages L14 from cached ndarray
    # (no re-hash!), and fires next-chunk _pending_engram_prefetch after L14.
    _run_intervening_decode(h, decode_tokens=4)
    next_chunk_prefetched = [0]
    h.model.set_prefill_layer_segment("req-pf", (14, 21), is_final=True)
    h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    assert early_1_calls == [1]
    assert l14.stage_events[-1][2] is early_1
    h.model._pending_engram_prefetch = lambda: next_chunk_prefetched.__setitem__(
        0, next_chunk_prefetched[0] + 1
    )
    h.model(ids, positions, None, ced_indices=ced_indices)
    assert next_chunk_prefetched == [1]
    assert l1.fifo == [] and l14.fifo == []

    # Verify DeepseekV41ModelState.prepare_inputs disables _pending_engram_prefetch on
    # non-final segments and re-enables it on final segments — BOTH when L14 is in the
    # final segment ([14, 21)) AND when no Engram layer is in the final segment ([20, 40)).
    import sys

    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    monkeypatch.setitem(
        sys.modules,
        "spark_ds41.tilelang.lookback",
        SimpleNamespace(gather_lookback=lambda *a, **kw: None),
    )
    monkeypatch.setattr(
        DefaultModelState,
        "prepare_inputs",
        lambda self, input_batch, req_states: {},
    )

    state = object.__new__(DeepseekV41ModelState)
    state.lookback_token_ids = lb
    state.disk_engram_models = (h.model,)
    state.ced_state = None
    state.steering = None
    state.lora_runtime = None
    state._mm_admit_drain_before_stage = False
    state._mm_admit_in_step = False
    prefetch_sentinel_calls = [0]

    def _sentinel_prefetch():
        prefetch_sentinel_calls[0] += 1

    monkeypatch.setattr(
        state, "_early_engram_ids", lambda m, ib, active_layers=None: (early_0, _make_early_1)
    )
    monkeypatch.setattr(
        state, "_make_engram_prefetch", lambda m, ib: _sentinel_prefetch
    )

    fake_batch = SimpleNamespace(input_ids=ids, query_start_loc=qsl, idx_mapping=None)
    fake_reqs = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=None),
        all_token_ids=SimpleNamespace(gpu=None),
    )

    # Non-final segment 0 [0, 2) (contains L1, not final): next-chunk prefetch stays None.
    h.model.set_prefill_layer_segment("req-ms", (0, 2), is_final=False)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert h.model._pending_engram_prefetch is None
    l1.fifo.clear()

    # Non-final segment [2, 8) (no Engram layer): next-chunk prefetch stays None.
    h.model.set_prefill_layer_segment("req-ms", (2, 8), is_final=False)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert h.model._pending_engram_prefetch is None

    # Non-final segment [14, 15) (ends right after L14, no post-Engram window): stays None.
    h.model.set_prefill_layer_segment("req-ms", (14, 15), is_final=False)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert h.model._pending_engram_prefetch is None
    l14.fifo.clear()

    # Non-final segment [14, 20) (includes post-L14 layers 15..19): arms next-chunk prefetch.
    h.model.set_prefill_layer_segment("req-ms", (14, 20), is_final=False)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert h.model._pending_engram_prefetch is _sentinel_prefetch
    h.model._pending_engram_prefetch = None
    l14.fifo.clear()

    # Final segment [14, 21) (contains L14, final): next-chunk prefetch enabled!
    h.model.set_prefill_layer_segment("req-ms", (14, 21), is_final=True)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert h.model._pending_engram_prefetch is _sentinel_prefetch
    h.model._pending_engram_prefetch = None
    l14.fifo.clear()

    # Final segment [20, 40) (no Engram layer, final): next-chunk prefetch enabled
    # and executed cleanly by forward()!
    h.model._ced_encoder_only = False
    h.model.set_prefill_layer_segment("req-ms", (0, 20), is_final=False)
    h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    h.model(ids, positions, None)
    h.model.set_prefill_layer_segment("req-ms", (20, 40), is_final=True)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert h.model._pending_engram_prefetch is _sentinel_prefetch
    h.model(ids, positions, None)
    assert prefetch_sentinel_calls == [1]


# ---------------------------------------------------------------------------
# 6. clear_paused_prefill, error guards, and wrapper pass-throughs
# ---------------------------------------------------------------------------


def test_clear_paused_prefill_and_error_guards(monkeypatch):
    tokens = 8
    ids = torch.arange(1, 1 + tokens, dtype=torch.int32)
    positions = torch.arange(10, 10 + tokens, dtype=torch.int64)
    h = _build_synthetic_model(monkeypatch, with_engram=False, with_sink=False)
    model = h.model

    assert model.has_paused_prefill() is False
    assert model.clear_paused_prefill() is False
    assert model.clear_paused_prefill(["req-a"]) is False

    # Resume without carry fails closed and clears _active_prefill_segment.
    model.set_prefill_layer_segment("req-a", (2, 8), is_final=False)
    with pytest.raises(RuntimeError, match="no paused prefill carry"):
        model(ids, positions, None)
    assert model._active_prefill_segment is None

    # Pause at layer 2.
    model.set_prefill_layer_segment("req-a", (0, 2), is_final=False)
    model(ids, positions, None)
    assert model.has_paused_prefill() is True
    assert model._active_prefill_segment is None

    # Wrong req_id fails closed without dropping the live carry.
    model.set_prefill_layer_segment("req-other", (2, 8), is_final=False)
    with pytest.raises(RuntimeError, match="req_id mismatch"):
        model(ids, positions, None)
    assert model._active_prefill_segment is None
    assert model.has_paused_prefill() is True

    # Wrong start_layer fails closed.
    model.set_prefill_layer_segment("req-a", (8, 14), is_final=False)
    with pytest.raises(RuntimeError, match="layer mismatch"):
        model(ids, positions, None)
    assert model.has_paused_prefill() is True

    # Non-matching clear_paused_prefill leaves carry intact.
    assert model.clear_paused_prefill(["req-other"]) is False
    assert model.has_paused_prefill() is True

    # Matching clear_paused_prefill removes carry.
    assert model.clear_paused_prefill({"req-other", "req-a"}) is True
    assert model.has_paused_prefill() is False
    assert model.clear_paused_prefill() is False

    # Unconditional clear_paused_prefill(None).
    model.set_prefill_layer_segment("req-b", (0, 2), is_final=False)
    model(ids, positions, None)
    assert model.has_paused_prefill() is True
    assert model.clear_paused_prefill(None) is True
    assert model.has_paused_prefill() is False

    # Wrapper pass-throughs on DeepseekV41LLMForCausalLM and DeepseekV41ForCausalLM.
    llm = native.DeepseekV41LLMForCausalLM.__new__(native.DeepseekV41LLMForCausalLM)
    nn.Module.__init__(llm)
    llm.model = model
    vl = vl_model.DeepseekV41ForCausalLM.__new__(vl_model.DeepseekV41ForCausalLM)
    nn.Module.__init__(vl)
    vl.language_model = llm

    vl.set_prefill_layer_segment("req-vl", (0, 2), is_final=False)
    assert model._active_prefill_segment == ("req-vl", (0, 2), False)
    vl(ids, positions)
    assert vl.has_paused_prefill() is True
    assert llm.has_paused_prefill() is True
    assert vl.clear_paused_prefill(["req-vl"]) is True
    assert vl.has_paused_prefill() is False


@pytest.mark.parametrize("aux_layers", [(), (10, 20, 30)])
def test_a_restored_prompt_row_runs_no_layer(monkeypatch, aux_layers):
    """A cached prompt's last row comes back as the step's output. No layer runs, no
    Engram row is staged, and a prefill paused between two layers stays paused."""
    tokens = 8
    ids = torch.arange(1, 1 + tokens, dtype=torch.int32)
    positions = torch.arange(10, 10 + tokens, dtype=torch.int64)
    h = _build_synthetic_model(
        monkeypatch, with_engram=True, with_sink=True, aux_layers=aux_layers
    )
    model = h.model
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lookback = torch.full((1, 3), -1, dtype=torch.int32)
    model.set_prefill_layer_segment("req-long", (0, 2), is_final=False)
    model.prepare_disk_engram(ids, qsl, lookback, early=None)
    model(ids, positions, None)
    carry = model._paused_prefill_carry
    ran = (len(h.exec_log), list(h.embed_calls), list(h.norm_calls))

    llm = native.DeepseekV41LLMForCausalLM.__new__(native.DeepseekV41LLMForCausalLM)
    nn.Module.__init__(llm)
    llm.model = model
    row, columns = torch.arange(16.0), torch.arange(4.0)
    llm.restore_prompt_row("req-repeat", row, columns)
    assert model.active_segment_engram_layer_indices() == ()
    out = llm(ids[:3], positions[:3])
    if aux_layers:
        out, aux = out
        assert aux == []
    assert torch.equal(out, row.expand(3, -1)) and out.is_contiguous()
    assert torch.equal(model._sink_columns[:3], columns.expand(3, -1))
    assert (len(h.exec_log), list(h.embed_calls), list(h.norm_calls)) == ran
    assert model._paused_prefill_carry is carry
    assert model._active_prefill_segment is None

    # The next step is an ordinary one.
    model.set_prefill_layer_segment("req-long", (2, 40), is_final=True)
    model.prepare_disk_engram(ids, qsl, lookback, early=None)
    model(ids, positions, None)
    assert len(h.exec_log) > ran[0] and not model.has_paused_prefill()


# ---------------------------------------------------------------------------
# 7. CUDA 0-ULP test (runs when GPU is present)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_five_segment_cuda_bit_identity_and_sinkhorn_sync(monkeypatch):
    device = torch.device("cuda")
    tokens = 16
    ids = torch.arange(10, 10 + tokens, dtype=torch.int32, device=device)
    positions = torch.arange(100, 100 + tokens, dtype=torch.int64, device=device)
    qsl = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    lb = torch.full((1, 3), -1, dtype=torch.int32, device=device)

    wait_sinkhorn_calls: list[torch.device] = []
    l2_join_calls: list[int] = []
    monkeypatch.setattr(
        native.kernels,
        "wait_sinkhorn",
        lambda dev=None: wait_sinkhorn_calls.append(dev),
    )
    monkeypatch.setattr(
        native.l2_prefetch,
        "join",
        lambda: l2_join_calls.append(1),
    )

    ref_h = _build_synthetic_model(
        monkeypatch,
        with_engram=True,
        with_sink=True,
        dtype=torch.bfloat16,
        device=device,
    )
    ref_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
    ref_out, ref_aux = ref_h.model(ids, positions, None)

    seg_h = _build_synthetic_model(
        monkeypatch,
        with_engram=True,
        with_sink=True,
        dtype=torch.bfloat16,
        device=device,
    )
    wait_sinkhorn_calls.clear()
    l2_join_calls.clear()
    segments = [
        ((0, 2), False),
        ((2, 8), False),
        ((8, 14), False),
        ((14, 20), False),
        ((20, 40), True),
    ]
    seg_out = None
    seg_aux = None
    for bounds, is_final in segments:
        seg_h.model.set_prefill_layer_segment("req-cuda", bounds, is_final=is_final)
        seg_h.model.prepare_disk_engram(ids, qsl, lb, early=None)
        out, aux = seg_h.model(ids, positions, None)
        if not is_final:
            _run_intervening_decode(seg_h, decode_tokens=4)
        else:
            seg_out, seg_aux = out, aux

    assert seg_out is not None and seg_aux is not None
    assert len(wait_sinkhorn_calls) >= 4
    assert len(l2_join_calls) >= 5
    assert torch.equal(seg_out, ref_out)
    for actual, expected in zip(seg_aux, ref_aux, strict=True):
        assert torch.equal(actual, expected)


def test_skip_gather_lookback_on_non_engram_segments_and_segment_prep_cache(
    monkeypatch,
):
    """Non-Engram segments ([2, 8), [8, 14), [20, 40)) skip gather_lookback,
    and SparkModelRunnerMixin caches/reuses segment prep across consecutive
    segments while invalidating on intervening steps, state changes, or final
    segments."""
    import sys

    import numpy as np
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from spark_ds41.model.model_state import DeepseekV41ModelState
    from spark_ds41.runner.mixin import SparkModelRunnerMixin

    tokens = 12
    ids = torch.arange(1, 1 + tokens, dtype=torch.int32)
    qsl = torch.tensor([0, tokens], dtype=torch.int32)
    lb = torch.zeros((1, 3), dtype=torch.int32)
    h = _build_synthetic_model(monkeypatch, with_engram=True, with_sink=False)

    lookback_calls: list[int] = []
    monkeypatch.setitem(
        sys.modules,
        "spark_ds41.tilelang.lookback",
        SimpleNamespace(gather_lookback=lambda *a, **kw: lookback_calls.append(1)),
    )
    monkeypatch.setattr(
        DefaultModelState,
        "prepare_inputs",
        lambda self, input_batch, req_states: {},
    )

    state = object.__new__(DeepseekV41ModelState)
    state.lookback_token_ids = lb
    state.disk_engram_models = (h.model,)
    state.ced_state = None
    state.steering = None
    state.lora_runtime = None
    state._mm_admit_drain_before_stage = False
    state._mm_admit_in_step = False
    monkeypatch.setattr(
        state, "_early_engram_ids", lambda m, ib, active_layers=None: None
    )
    monkeypatch.setattr(state, "_make_engram_prefetch", lambda m, ib: (lambda: None))

    fake_batch = SimpleNamespace(input_ids=ids, query_start_loc=qsl, idx_mapping=None)
    fake_reqs = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=None),
        all_token_ids=SimpleNamespace(gpu=None),
    )

    # [0, 2) has L1 -> runs gather_lookback.
    h.model.set_prefill_layer_segment("req-lb", (0, 2), is_final=False)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert len(lookback_calls) == 1

    # [2, 8), [8, 14), [20, 40) have NO Engram layer -> skip gather_lookback.
    for bounds, is_final in (((2, 8), False), ((8, 14), False), ((20, 40), True)):
        h.model.set_prefill_layer_segment("req-lb", bounds, is_final=is_final)
        state.prepare_inputs(fake_batch, fake_reqs)
    assert len(lookback_calls) == 1

    # [14, 21) has L14 -> runs gather_lookback again.
    h.model.set_prefill_layer_segment("req-lb", (14, 21), is_final=True)
    state.prepare_inputs(fake_batch, fake_reqs)
    assert len(lookback_calls) == 2

    # SparkModelRunnerMixin segment prep cache contract.
    runner = object.__new__(SparkModelRunnerMixin)
    runner.dcp_size = 1
    runner.pcp_manager = None
    runner.lora_config = None
    runner.model = SimpleNamespace(clear_paused_prefill=lambda req_ids=None: True)
    runner.req_states = SimpleNamespace(
        req_id_to_index={"req-1": 0},
        num_computed_tokens_np=np.array([16384], dtype=np.int32),
    )
    bdesc = SimpleNamespace(num_ubatches=1, num_tokens=32768)

    def _sched(seg, final, *, finished=(), new=(), enc=()):
        return SimpleNamespace(
            prefill_layer_segment=seg,
            prefill_segment_final=final,
            num_scheduled_tokens={"req-1": 32768},
            finished_req_ids=set(finished),
            preempted_req_ids=set(),
            scheduled_new_reqs=list(new),
            scheduled_encoder_inputs=dict(enc),
            encoder_input_updates={},
        )

    prep_tuple = ("ib", "bt", "sm", "sm_by_layer", "attn_meta")
    s0 = _sched((0, 2), False)
    assert runner._spark_try_reuse_segment_prep(s0, bdesc, 0) is None
    runner._spark_store_segment_prep(s0, bdesc, 0, prep_tuple)

    # Consecutive resumed segment [2, 8) reuses cached prep.
    s1 = _sched((2, 8), False)
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 0) is prep_tuple

    # Final segment [14, 21) can reuse cached prep, and storing/invalidating clears it.
    s_final = _sched((14, 21), True)
    assert runner._spark_try_reuse_segment_prep(s_final, bdesc, 0) is prep_tuple
    runner._spark_store_segment_prep(s_final, bdesc, 0, prep_tuple)
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 0) is None

    # Intervening finished/new request invalidates cached prep.
    runner._spark_store_segment_prep(s0, bdesc, 0, prep_tuple)
    assert runner._spark_try_reuse_segment_prep(_sched((2, 8), False, new=["x"]), bdesc, 0) is None
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 0) is None

    # clear_paused_prefill also invalidates cached prep.
    runner._spark_store_segment_prep(s0, bdesc, 0, prep_tuple)
    runner._spark_clear_paused_prefill(["req-1"])
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 0) is None

    # Configured LoRA still reuses cache on non-LoRA requests, skips active LoRAs.
    runner.lora_config = SimpleNamespace(max_loras=1)
    runner._spark_store_segment_prep(s0, bdesc, 0, prep_tuple)
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 0) is prep_tuple
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 1) is None
    runner._spark_store_segment_prep(s0, bdesc, 1, prep_tuple)
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 1) is None

    # Without lora_config, num_active_loras carries cudagraph_dispatch_case (e.g. steered/lite=1).
    runner.lora_config = None
    runner._spark_store_segment_prep(s0, bdesc, 1, prep_tuple)
    assert runner._spark_try_reuse_segment_prep(s1, bdesc, 1) is prep_tuple


def test_mid_group_cut_preserves_topk_indices_across_intervening_clobber(monkeypatch):
    """Cutting inside an indexer group (index_source_layer_id < seg_end)
    saves topk_indices_buffer on pause, restores it on resume after an
    intervening step clobbers topk_indices_buffer, reuses the saved clone
    across consecutive mid-group cuts, and releases it at the next source."""
    h = _build_synthetic_model(
        monkeypatch,
        num_layers=10,
        ced_decoder_start=9,
        aux_layers=(),
        with_engram=False,
        with_sink=False,
    )
    device = torch.device("cpu")
    num_tokens = 12
    h.model.topk_indices_buffer = torch.zeros((32, 4), dtype=torch.int32, device=device)
    # Assign indexer groups: layers 0..1 SWA (None), layers 2..7 source=2, layers 8..9 source=8.
    for idx, layer in enumerate(h.model.layers):
        if idx < 2:
            src = None
        elif idx < 8:
            src = 2
        else:
            src = 8
        layer.attn.index_source_layer_id = src

    assert h.model._segment_topk_source_layer(1) is None
    assert h.model._segment_topk_source_layer(2) is None
    assert h.model._segment_topk_source_layer(4) == 2
    assert h.model._segment_topk_source_layer(6) == 2
    assert h.model._segment_topk_source_layer(8) is None
    assert h.model._segment_topk_source_layer(9) == 8

    # Hook layer 2 to populate topk_indices_buffer and layers 4/6 to record what they observe.
    expected_topk = (
        torch.arange(num_tokens * 4, dtype=torch.int32, device=device).view(
            num_tokens, 4
        )
        + 100
    )
    observed: dict[int, torch.Tensor] = {}
    orig_forwards = {}
    for idx in (2, 4, 6):
        layer = h.model.layers[idx]
        orig_forwards[idx] = layer.forward

        def _make_wrapped(layer_idx, fn):
            def _wrapped(*args, **kwargs):
                if layer_idx == 2:
                    h.model.topk_indices_buffer[:num_tokens].copy_(expected_topk)
                else:
                    observed[layer_idx] = h.model.topk_indices_buffer[:num_tokens].clone()
                return fn(*args, **kwargs)

            return _wrapped

        layer.forward = _make_wrapped(idx, orig_forwards[idx])

    ids = torch.arange(1, num_tokens + 1, dtype=torch.long, device=device)
    pos = torch.arange(num_tokens, dtype=torch.long, device=device)

    # Segment [0, 2): SWA only -> no topk carry saved.
    h.model.set_prefill_layer_segment("req-topk", (0, 2), is_final=False)
    h.model.forward(ids, pos, None)
    assert h.model._paused_prefill_carry is not None
    assert h.model._paused_prefill_carry.saved_topk_indices is None

    # Segment [2, 4): layer 2 populates topk_indices_buffer -> saved at cut 4.
    h.model.set_prefill_layer_segment("req-topk", (2, 4), is_final=False)
    h.model.forward(ids, pos, None)
    carry_at_4 = h.model._paused_prefill_carry
    assert carry_at_4 is not None
    assert carry_at_4.saved_topk_source_layer == 2
    assert carry_at_4.saved_topk_indices is not None
    assert torch.equal(carry_at_4.saved_topk_indices, expected_topk)
    saved_ptr = carry_at_4.saved_topk_indices.data_ptr()

    # Intervening decode clobbers topk_indices_buffer!
    h.model.topk_indices_buffer.fill_(-999)

    # Segment [4, 6): restores topk_indices_buffer for layer 4 and reuses saved clone at cut 6.
    h.model.set_prefill_layer_segment("req-topk", (4, 6), is_final=False)
    h.model.forward(ids, pos, None)
    assert torch.equal(observed[4], expected_topk)
    carry_at_6 = h.model._paused_prefill_carry
    assert carry_at_6 is not None
    assert carry_at_6.saved_topk_source_layer == 2
    assert carry_at_6.saved_topk_indices is not None
    assert carry_at_6.saved_topk_indices.data_ptr() == saved_ptr

    # Intervening decode clobbers topk_indices_buffer again!
    h.model.topk_indices_buffer.fill_(-888)

    # Segment [6, 8): restores for layer 6, then crosses into layer 8 (fresh source) -> releases carry.
    h.model.set_prefill_layer_segment("req-topk", (6, 8), is_final=False)
    h.model.forward(ids, pos, None)
    assert torch.equal(observed[6], expected_topk)
    carry_at_8 = h.model._paused_prefill_carry
    assert carry_at_8 is not None
    assert carry_at_8.saved_topk_indices is None
    assert carry_at_8.saved_topk_source_layer is None


def test_non_final_segment_exit_awaits_rank_order_parts_finish_tail(monkeypatch):
    """Non-final segment exit must call ``RankOrderParts.finish()`` before
    cloning ``hidden_states.packed`` so any deferred banded RDMA tail lands
    in the carry buffer before the clone reads it."""
    num_tokens = 8
    h = _build_synthetic_model(
        monkeypatch,
        num_layers=6,
        hidden_size=16,
        max_tokens=32,
        ced_decoder_start=4,
        aux_layers=(),
        with_engram=False,
        with_sink=False,
        sp_min_rows=4,
        sp_world_size=2,
        sp_rank=0,
        sp_unreduced=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    finished = [False]
    orig_l1_forward = h.model.layers[1].forward

    class _DeferredTailParts(_StubRankOrderParts):
        def finish(self) -> None:
            finished[0] = True
            self.packed.fill_(7.25)

    def _wrapped_l1(*args, **kwargs):
        hidden, residual, post_mix, res_mix, pre_mix = orig_l1_forward(*args, **kwargs)
        buf = h.scratch.sp_parts_buffer[:2, : residual.shape[0]].zero_()
        return _DeferredTailParts(buf), residual, post_mix, res_mix, pre_mix

    h.model.layers[1].forward = _wrapped_l1
    ids = torch.arange(1, num_tokens + 1, dtype=torch.long)
    pos = torch.arange(num_tokens, dtype=torch.long)
    h.model.set_prefill_layer_segment("req-tail", (0, 2), is_final=False)
    h.model.forward(ids, pos, None)

    assert finished[0] is True
    carry = h.model._paused_prefill_carry
    assert carry is not None
    assert carry.is_unreduced_parts is True
    assert torch.all(carry.hidden_states == 7.25)
    assert carry.hidden_states.data_ptr() != h.scratch.sp_parts_buffer.data_ptr()


def test_non_final_segment_exit_preserves_rank_order_parts_addend(monkeypatch):
    """Non-final segment exit must save and clone ``RankOrderParts.addend`` when
    workspace-backed and restore it as ``addend=...`` when the segment resumes."""
    num_tokens = 8
    h = _build_synthetic_model(
        monkeypatch,
        num_layers=6,
        hidden_size=16,
        max_tokens=32,
        ced_decoder_start=4,
        aux_layers=(),
        with_engram=False,
        with_sink=False,
        sp_min_rows=4,
        sp_world_size=2,
        sp_rank=0,
        sp_unreduced=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    @dataclass(frozen=True)
    class _AddendParts(_StubRankOrderParts):
        addend: torch.Tensor | None = None

        def sum(self) -> torch.Tensor:
            out = self.packed.float().sum(dim=0)
            if self.addend is not None:
                out = out + self.addend.float()
            return out.to(self.packed.dtype)

    orig_l1_forward = h.model.layers[1].forward
    orig_l2_forward = h.model.layers[2].forward
    saved_expected_addend: list[torch.Tensor] = []
    resumed_seen: list[tuple[torch.Tensor | None, int | None]] = []

    def _wrapped_l1(*args, **kwargs):
        hidden, residual, post_mix, res_mix, pre_mix = orig_l1_forward(*args, **kwargs)
        rows = residual.shape[0]
        packed_buf = h.scratch.sp_parts_buffer[:2, :rows].zero_()
        packed_buf.fill_(1.5)
        # Back addend by a reusable workspace buffer so pause must clone it.
        addend_buf = h.scratch.moe_output_buffer[:rows]
        addend_buf.copy_(
            torch.arange(rows * residual.shape[-1], dtype=residual.dtype).view(
                rows, residual.shape[-1]
            )
            + 0.25
        )
        saved_expected_addend.append(addend_buf.clone())
        return (
            _AddendParts(packed_buf, addend=addend_buf),
            residual,
            post_mix,
            res_mix,
            pre_mix,
        )

    def _wrapped_l2(hidden_states, *args, **kwargs):
        hs = hidden_states[-1] if isinstance(hidden_states, list) else hidden_states
        add = getattr(hs, "addend", None)
        resumed_seen.append(
            (
                add.clone() if isinstance(add, torch.Tensor) else None,
                add.data_ptr() if isinstance(add, torch.Tensor) else None,
            )
        )
        return orig_l2_forward(hidden_states, *args, **kwargs)

    h.model.layers[1].forward = _wrapped_l1
    h.model.layers[2].forward = _wrapped_l2
    ids = torch.arange(1, num_tokens + 1, dtype=torch.long)
    pos = torch.arange(num_tokens, dtype=torch.long)

    h.model.set_prefill_layer_segment("req-addend", (0, 2), is_final=False)
    h.model.forward(ids, pos, None)

    carry = h.model._paused_prefill_carry
    assert carry is not None
    assert carry.is_unreduced_parts is True
    assert carry.parts_cls is _AddendParts
    assert carry.hidden_addend is not None
    assert carry.hidden_addend.data_ptr() != h.scratch.moe_output_buffer.data_ptr()
    assert torch.equal(carry.hidden_addend, saved_expected_addend[0])

    # Clobber shared scratch buffers before resuming to catch aliasing bugs.
    h.scratch.sp_parts_buffer.fill_(float("nan"))
    h.scratch.moe_output_buffer.fill_(float("nan"))

    h.model.set_prefill_layer_segment("req-addend", (2, 6), is_final=True)
    h.model.forward(ids, pos, None)

    assert len(resumed_seen) == 1
    seen_addend, seen_ptr = resumed_seen[0]
    assert seen_addend is not None
    assert seen_ptr != h.scratch.moe_output_buffer.data_ptr()
    assert torch.equal(seen_addend, saved_expected_addend[0])
