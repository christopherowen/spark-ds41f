# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLP steering: the fail-closed reader, the projection, and the off state."""

import hashlib
import math
import os
import struct

import numpy as np
import pytest
import torch

from vllm import envs
from spark_ds41.model import glp

NUM_LAYERS = 8
HIDDEN = 16
STREAMS = 4
LAYERS = (1, 2, 5)
METADATA = {
    "general.base_model.0.name": "test-model",
    "glp.mode": "project",
    "glp.spec_version": 1,
    "glp.rank": 1,
    "glp.hook_point": glp.HOOK_POINT,
    "glp.alpha_default": 0.75,
    "glp.layer_ids_zero_based": "1,2,5",
}
STEER_ENV = ("WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_MODEL")
STEERED = "model-weightless"
MAX_TOKENS = 64


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(value) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<I?", 7, value)
    if isinstance(value, int):
        return struct.pack("<II", 4, value)
    if isinstance(value, float):
        return struct.pack("<If", 6, value)
    return struct.pack("<I", 8) + _string(value)


def write_gguf(path, metadata, tensors, *, version=3, kind=0, trailing=b""):
    """A GGUF file as llama.cpp's writer lays it out, aligned to 32 bytes."""
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(metadata))
    for key, value in metadata.items():
        header += _string(key) + _value(value)
    blobs, offset = [], 0
    for name, values in tensors.items():
        values = np.asarray(values, dtype="<f4")
        dims = values.shape[::-1]
        header += _string(name) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
        header += struct.pack("<IQ", kind, offset)
        blob = values.tobytes()
        blob += b"\0" * (-len(blob) % 32)
        blobs.append(blob)
        offset += len(blob)
    header += b"\0" * (-len(header) % 32)
    path.write_bytes(header + b"".join(blobs) + trailing)
    return str(path)


def unit(seed: int, width: int = HIDDEN) -> np.ndarray:
    vector = np.random.default_rng(seed).standard_normal(width)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def glp_file(tmp_path, metadata=None, tensors=None, **kwargs):
    merged = dict(METADATA)
    for key, value in (metadata or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    if tensors is None:
        tensors = {f"direction.{layer}": unit(layer) for layer in LAYERS}
    return write_gguf(tmp_path / "vector.gguf", merged, tensors, **kwargs)


@pytest.fixture(autouse=True)
def _no_steering_env(monkeypatch):
    for name in STEER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("WEIGHTLESS_STEER_ALPHA", raising=False)
    monkeypatch.delenv("WEIGHTLESS_STEER_GENERATION_DEFAULTS", raising=False)


# The container reader.


def test_reader_returns_the_metadata_and_tensors(tmp_path):
    path = glp_file(tmp_path)
    metadata, tensors = glp.read_gguf(path)
    assert metadata["glp.mode"] == "project"
    assert metadata["glp.spec_version"] == 1
    assert metadata["glp.alpha_default"] == pytest.approx(0.75)
    assert sorted(tensors) == [f"direction.{layer}" for layer in LAYERS]
    for layer in LAYERS:
        np.testing.assert_array_equal(tensors[f"direction.{layer}"], unit(layer))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"version": 2}, "GGUF version 2"),
        ({"kind": 1}, "not F32"),
        ({"trailing": b"\x7f" * 64}, "unexpected bytes"),
        ({"tensors": {"direction.1": np.zeros((2, HIDDEN))}}, "not 1-D"),
    ],
)
def test_reader_refuses_what_it_cannot_read(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        glp.read_gguf(glp_file(tmp_path, **kwargs))


def test_reader_refuses_a_file_that_is_not_gguf(tmp_path):
    path = tmp_path / "vector.gguf"
    path.write_bytes(b"PK\x03\x04" + b"\0" * 60)
    with pytest.raises(ValueError, match="not a GGUF file"):
        glp.read_gguf(str(path))


def test_reader_refuses_a_truncated_file(tmp_path):
    glp_file(tmp_path)
    path = tmp_path / "vector.gguf"
    path.write_bytes(path.read_bytes()[:-40])
    with pytest.raises(ValueError, match="outside the file|truncated"):
        glp.read_gguf(str(path))


# The GLP contract.


def test_directions_land_on_their_own_layer_numbers(tmp_path):
    directions, alpha = glp.read_glp(glp_file(tmp_path), NUM_LAYERS, HIDDEN)
    assert sorted(directions) == list(LAYERS)
    assert alpha == pytest.approx(0.75)
    for layer in LAYERS:
        np.testing.assert_allclose(directions[layer], unit(layer), atol=1e-7)
        assert np.linalg.norm(directions[layer]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "metadata, tensors, message",
    [
        ({"glp.mode": None}, None, "absent mode means 'add'"),
        ({"glp.mode": "add"}, None, "never adds"),
        ({"glp.spec_version": None}, None, "spec_version"),
        ({"glp.spec_version": 5}, None, "spec_version"),
        ({"glp.spec_version": True}, None, "spec_version"),
        ({"glp.spec_version": 1, "glp.hook_point": glp.FOLD_HOOK_POINT}, None, "requires glp.spec_version >= 3"),
        ({"glp.spec_version": 2, "glp.hook_point": glp.FOLD_HOOK_POINT}, None, "requires glp.spec_version >= 3"),
        ({"glp.rank": 2}, None, "spec_version >= 2"),
        ({"glp.dir_scales": "1.0"}, None, "spec_version >= 2"),
        ({"glp.layer_scales": "1:1.0"}, None, "spec_version >= 2"),
        ({"glp.clamp": "relu"}, None, "spec_version >= 4"),
        ({"glp.stream_convention": "mean"}, None, "spec_version >= 4"),
        ({"glp.layer_biases": "1:0.1"}, None, "spec_version >= 4"),
        ({"glp.orientation_margin": "1:0.5"}, None, "spec_version >= 4"),
        ({"glp.probe_sha256": "a" * 64}, None, "spec_version >= 4"),
        ({"glp.clamp_tau": 0.1}, None, "spec_version >= 4"),
        ({"glp.layer_taus": "1:0.1"}, None, "spec_version >= 4"),
        ({"glp.hook_point": None}, None, "hook_point"),
        ({"glp.hook_point": "ffn_out_pre_residual"}, None, "hook_point"),
        ({"glp.alpha_default": math.nan}, None, "alpha_default"),
        ({"glp.alpha_default": math.inf}, None, "alpha_default"),
        ({"glp.layer_ids_zero_based": "1,2,6"}, None, "disagrees"),
        ({"glp.content_sha256": "0" * 64}, None, "content_sha256"),
        ({"glp.content_sha256": ""}, None, "content_sha256"),
        ({}, {"direction.0": unit(0)}, "direction.0"),
        ({"glp.spec_version": 4, "glp.hook_point": glp.FOLD_HOOK_POINT}, {"direction.0": unit(0)}, "direction.0"),
        ({}, {f"direction.{NUM_LAYERS}": unit(9)}, "outside layers"),
        ({}, {"direction.1": unit(1, HIDDEN + 1)}, "width"),
        ({}, {"direction.1": np.full(HIDDEN, np.nan)}, "not finite"),
        ({}, {"direction.1": 2 * unit(1)}, "norm"),
        ({}, {"bias.1": unit(1)}, "not a direction"),
        ({}, {"direction.1": unit(1), "probe.1": unit(1)}, "spec_version >= 4"),
        ({}, {}, "no direction tensors"),
    ],
)
def test_reader_refuses_files_it_cannot_apply_exactly(
    tmp_path, metadata, tensors, message
):
    if tensors is not None:
        metadata = {"glp.layer_ids_zero_based": None, **metadata}
    path = glp_file(tmp_path, metadata=metadata, tensors=tensors)
    with pytest.raises(ValueError, match=message):
        glp.read_glp(path, NUM_LAYERS, HIDDEN)


def test_fold_hook_spec_v3_directions_and_content_sha256_are_read(tmp_path, monkeypatch):
    digest = hashlib.sha256()
    for layer in LAYERS:
        digest.update(unit(layer).astype("<f4").tobytes())
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": glp.FOLD_SPEC_VERSION,
            "glp.hook_point": glp.FOLD_HOOK_POINT,
            "glp.alpha_default": 3.5,
            "glp.content_sha256": digest.hexdigest(),
        },
    )
    directions, alpha = glp.read_glp(path, NUM_LAYERS, HIDDEN)
    assert sorted(directions) == list(LAYERS)
    assert alpha == pytest.approx(3.5)
    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.hook_point == glp.FOLD_HOOK_POINT
    assert module.mean_streams is True
    assert module.alpha.item() == pytest.approx(3.5)


def test_a_transferred_vector_is_read(tmp_path):
    path = glp_file(tmp_path, metadata={"glp.derived_at": "ffn_out_pre_residual"})
    directions, _ = glp.read_glp(path, NUM_LAYERS, HIDDEN)
    assert sorted(directions) == list(LAYERS)


# Steering on and off.


def steer(monkeypatch, path) -> None:
    monkeypatch.setenv("WEIGHTLESS_STEER_PATH", path)
    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", STEERED)


def test_unset_means_no_steering_module():
    assert glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS) is None


def test_steering_stacks_the_file_directions(tmp_path, monkeypatch):
    steer(monkeypatch, glp_file(tmp_path))
    steering = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert steering.directions.shape == (NUM_LAYERS, HIDDEN)
    assert steering.directions.dtype == torch.float32
    for layer in range(NUM_LAYERS):
        expected = unit(layer) if layer in LAYERS else np.zeros(HIDDEN)
        np.testing.assert_allclose(steering.directions[layer], expected, atol=1e-7)
    assert steering.alpha.item() == pytest.approx(0.75)
    assert steering.layers == frozenset(LAYERS)
    # Buffers, never weights: the checkpoint loader must not see them.
    assert dict(steering.named_parameters()) == {}
    assert steering.state_dict() == {}


@pytest.mark.parametrize("name", STEER_ENV)
def test_one_variable_without_the_other_is_refused(tmp_path, monkeypatch, name):
    steer(monkeypatch, glp_file(tmp_path))
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match="needs both"):
        glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)


@pytest.mark.parametrize("name", ["WEIGHTLESS_STEER_LAYERS"])
def test_the_file_is_applied_as_it_is(tmp_path, monkeypatch, name):
    steer(monkeypatch, glp_file(tmp_path))
    monkeypatch.setenv(name, "2")
    steering = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert steering.alpha.item() == pytest.approx(0.75)
    assert steering.layers == frozenset(LAYERS)


def test_the_alpha_override_replaces_the_file_default(tmp_path, monkeypatch, caplog):
    path = glp_file(tmp_path)
    steer(monkeypatch, path)
    monkeypatch.setenv("WEIGHTLESS_STEER_ALPHA", "2")
    with caplog.at_level("INFO", logger=glp.logger.name):
        steering = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert steering.alpha.item() == pytest.approx(2.0)
    assert steering.layers == frozenset(LAYERS)
    expected_sha = glp._file_sha256(path)[:16]
    assert any(
        "alpha=2.0 (alpha_default=0.75, source=override)" in rec.message
        and f"file_sha256={expected_sha}" in rec.message
        and "spec_version=1" in rec.message
        and f"layers={len(LAYERS)}" in rec.message
        for rec in caplog.records
    )


@pytest.mark.parametrize("raw", ["high", "0", "-1", "inf", "nan"])
def test_an_alpha_override_that_is_not_a_positive_number_is_refused(
    tmp_path, monkeypatch, raw
):
    steer(monkeypatch, glp_file(tmp_path))
    monkeypatch.setenv("WEIGHTLESS_STEER_ALPHA", raw)
    with pytest.raises(ValueError, match="WEIGHTLESS_STEER_ALPHA"):
        glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)


def test_a_missing_file_is_refused(tmp_path, monkeypatch):
    steer(monkeypatch, str(tmp_path / "missing.gguf"))
    with pytest.raises(FileNotFoundError):
        glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)


def test_a_file_without_alpha_is_refused(tmp_path, monkeypatch):
    steer(monkeypatch, glp_file(tmp_path, metadata={"glp.alpha_default": None}))
    with pytest.raises(ValueError, match="no glp.alpha_default"):
        glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)


def test_the_steering_variables_are_part_of_the_compile_key(monkeypatch):
    unsteered = envs.compile_factors()
    for name in (*STEER_ENV, "WEIGHTLESS_STEER_ALPHA"):
        assert name in unsteered
    monkeypatch.setenv("WEIGHTLESS_STEER_PATH", "/vectors/a.gguf")
    assert envs.compile_factors() != unsteered


def test_rows_start_unmarked(tmp_path, monkeypatch):
    steer(monkeypatch, glp_file(tmp_path))
    steering = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert steering.rows.dtype == torch.int32
    assert steering.rows.shape == (MAX_TOKENS,)
    assert bool((steering.rows == 0).all())


def test_a_step_reads_a_view_of_the_marks(tmp_path, monkeypatch):
    steer(monkeypatch, glp_file(tmp_path))
    steering = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    rows = steering.step_rows(5)
    assert rows.shape == (5,)
    assert rows.data_ptr() == steering.rows.data_ptr()
    with pytest.raises(ValueError, match="at most 64 rows"):
        steering.step_rows(MAX_TOKENS + 1)


# A layer's step: one TileLang launch (tilelang/glp.py) for a covered layer. The
# kernel's results are tests/kernels/test_deepseek_v41_tilelang_glp.py's.

WIDE = 5120


def steering(layers=LAYERS, *, hook_point: str = glp.HOOK_POINT) -> glp.GLPSteering:
    directions = torch.zeros(NUM_LAYERS, WIDE)
    for layer in layers:
        directions[layer] = torch.from_numpy(unit(layer, WIDE))
    return glp.GLPSteering(
        directions,
        0.75,
        STREAMS,
        list(layers),
        MAX_TOKENS,
        hook_point=hook_point,
    )


def _layer_outputs(tokens: int = 3):
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(tokens, WIDE, generator=generator).bfloat16()
    residual = torch.randn(tokens, STREAMS, WIDE, generator=generator).bfloat16()
    post_mix = torch.rand(tokens, STREAMS, generator=generator)
    res_mix = torch.rand(tokens, STREAMS, STREAMS, generator=generator)
    return x, residual, post_mix, res_mix


@pytest.fixture
def launches(monkeypatch):
    calls = []
    monkeypatch.setattr(glp.tilelang_glp, "glp_steer", lambda *args: calls.append(args))
    return calls


def test_a_layer_the_file_does_not_cover_launches_nothing(launches):
    x, residual, post_mix, res_mix = _layer_outputs()
    steering().steer(
        3, x, residual, post_mix, res_mix, torch.ones(3, dtype=torch.int32)
    )
    assert launches == []


def test_a_covered_layer_steers_its_write_in_place(launches):
    module = steering()
    x, residual, post_mix, res_mix = _layer_outputs()
    rows = torch.tensor([0, 1, 0], dtype=torch.int32)
    module.steer(5, x, residual, post_mix, res_mix, rows)
    ((parts, *rest),) = launches
    assert parts.shape == (1, 3, WIDE) and torch.equal(parts[0], x)
    assert rest[0] is residual and rest[1] is post_mix and rest[2] is res_mix
    assert rest[3] is rows
    assert torch.equal(rest[4], module.directions[5])
    assert rest[5] is module.alpha


def test_the_ranks_unreduced_parts_are_handed_on_as_they_are(launches):
    from spark_ds41.tilelang.collectives import RankOrderParts

    x, residual, post_mix, res_mix = _layer_outputs()
    packed = torch.stack([x, x, x])
    steering().steer(
        1,
        RankOrderParts(packed),
        residual,
        post_mix,
        res_mix,
        torch.ones(3, dtype=torch.int32),
    )
    assert launches[0][0] is packed


@pytest.mark.parametrize(
    "change",
    [
        lambda o: (o[0], o[1].float(), o[2], o[3], o[4]),
        lambda o: (o[0], o[1][:, :2], o[2], o[3], o[4]),
        lambda o: (o[0][:2], o[1], o[2], o[3], o[4]),
        lambda o: (o[0], o[1], o[2], o[3], o[4][:2]),
    ],
)
def test_only_the_models_streams_and_their_marks_are_steered(launches, change):
    outputs = (*_layer_outputs(), torch.ones(3, dtype=torch.int32))
    with pytest.raises(ValueError, match="BF16 streams"):
        steering().steer(1, *change(outputs))
    assert launches == []


@pytest.mark.parametrize("unreduced, worlds", [(False, (1,)), (True, (1, 4))])
def test_the_steering_is_declared_for_the_writes_it_takes(
    monkeypatch, unreduced, worlds
):
    import vllm.distributed

    declared = []
    monkeypatch.setattr(
        glp.tilelang_glp, "declare", lambda *shape: declared.append(shape)
    )
    monkeypatch.setattr(glp.sp_prefill, "unreduced_enabled", lambda: unreduced)
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 4
    )
    steering().declare_kernels()
    assert declared == [(STREAMS, WIDE, worlds)]

    declared_fold = []
    monkeypatch.setattr(
        glp.tilelang_glp,
        "declare",
        lambda *shape, **kwargs: declared_fold.append((shape, kwargs)),
    )
    steering(hook_point=glp.FOLD_HOOK_POINT).declare_kernels()
    assert declared_fold == [((STREAMS, WIDE, worlds), {"mean_streams": True})]


def test_fold_hook_steers_both_attention_write_and_stream_mean_fold(
    monkeypatch, launches
):
    from spark_ds41.tilelang.collectives import RankOrderParts

    write_calls = []
    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer_write", lambda *args: write_calls.append(args)
    )
    x, residual, post_mix, res_mix = _layer_outputs()
    rows = torch.tensor([0, 1, 0], dtype=torch.int32)

    # Spec v1 (residual_stream_post_layer) never steers the attention write.
    steering().steer_attn(5, x, rows)
    assert write_calls == []

    # Spec v3 (hc_fold_pre_engram) steers both the attention write and the
    # stream-mean fold on covered layers, and leaves uncovered layers alone.
    fold_module = steering(hook_point=glp.FOLD_HOOK_POINT)
    fold_module.steer_attn(3, x, rows)
    assert write_calls == []

    fold_module.steer_attn(5, x, rows)
    ((parts, attn_rows, attn_dir, attn_alpha),) = write_calls
    assert parts.shape == (1, 3, WIDE) and torch.equal(parts[0], x)
    assert attn_rows is rows
    assert torch.equal(attn_dir, fold_module.directions[5])
    assert attn_alpha is fold_module.alpha

    packed = torch.stack([x, x, x])
    fold_module.steer_attn(1, RankOrderParts(packed), rows)
    assert write_calls[-1][0] is packed

    fold_module.steer(5, x, residual, post_mix, res_mix, rows)
    assert launches[-1][-1] is True


def test_steer_attn_validates_write_and_row_shapes(monkeypatch):
    write_calls = []
    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer_write", lambda *args: write_calls.append(args)
    )
    fold_module = steering(hook_point=glp.FOLD_HOOK_POINT)
    x, _, _, _ = _layer_outputs()
    rows = torch.ones(3, dtype=torch.int32)
    for bad_x, bad_rows in (
        (x.float(), rows),
        (x[:, :2], rows),
        (x[:2], rows),
        (x, rows[:2]),
    ):
        with pytest.raises(ValueError, match="BF16 writes"):
            fold_module.steer_attn(1, bad_x, bad_rows)
    assert write_calls == []


def test_ced_compaction_aligns_steer_rows_for_attention_and_fold(monkeypatch):
    from types import SimpleNamespace
    from torch import nn
    from tests.models import test_deepseek_v4_1_ced_model as ced_test
    from spark_ds41.model import model as native

    monkeypatch.setattr(native, "gather_rows", ced_test._gather)
    monkeypatch.setattr(native, "scatter_rows", ced_test._scatter)
    monkeypatch.setattr(native.l2_prefetch, "ENABLED", False)

    seen: list[tuple[str, int, int, int, list[int]]] = []
    full_marks = torch.tensor([1, 0, 1, 0, 0, 1, 1, 0], dtype=torch.int32)

    class _Tracker:
        def step_rows(self, num_tokens: int) -> torch.Tensor:
            return full_marks[:num_tokens]

        def steer_attn(self, layer_idx: int, hidden_states, rows: torch.Tensor):
            seen.append(
                (
                    "attn",
                    layer_idx,
                    hidden_states.shape[0],
                    rows.shape[0],
                    rows.tolist(),
                )
            )

        def steer(
            self,
            layer_idx: int,
            hidden_states,
            residual,
            post_mix,
            res_mix,
            rows: torch.Tensor,
        ):
            seen.append(
                (
                    "fold",
                    layer_idx,
                    residual.shape[0],
                    rows.shape[0],
                    rows.tolist(),
                )
            )

    ids = torch.arange(8)
    positions = torch.arange(100, 108)
    inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 8
    indices = torch.tensor([2, 3, 6, 7, -1, -1])
    shared: dict[str, torch.Tensor | int] = {}
    row_work: list[tuple[str, int, int]] = []
    target = SimpleNamespace(
        embed_input_ids=lambda _: inputs,
        prefill_sp_min_rows=0,
        disk_engram=False,
        engram_hash=None,
        start_layer=0,
        end_layer=4,
        ced_decoder_start=2,
        layers=nn.ModuleList(ced_test._Layer(i, shared, row_work) for i in range(4)),
        aux_hidden_state_layers=set(),
        _sink_columns=None,
        _graph_out=lambda index, rows: None,
        glp=_Tracker(),
        norm=lambda hidden: hidden,
    )
    native.DeepseekV4Model.forward(target, ids, positions, None, ced_indices=indices)
    compacted_marks = [1, 0, 1, 0, 0, 0]
    assert seen == [
        ("attn", 0, 8, 8, full_marks.tolist()),
        ("fold", 0, 8, 8, full_marks.tolist()),
        ("attn", 1, 8, 8, full_marks.tolist()),
        ("fold", 1, 8, 8, full_marks.tolist()),
        ("attn", 2, 6, 6, compacted_marks),
        ("fold", 2, 6, 6, compacted_marks),
        ("attn", 3, 6, 6, compacted_marks),
        ("fold", 3, 6, 6, compacted_marks),
    ]


def test_an_inactive_step_skips_eager_steer_launches_but_still_checks_shapes(
    launches, monkeypatch
):
    write_calls = []
    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer_write", lambda *args: write_calls.append(args)
    )
    module = steering(hook_point=glp.FOLD_HOOK_POINT)
    module.step_active = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x, residual, post_mix, res_mix = _layer_outputs()
    rows = torch.zeros(3, dtype=torch.int32)
    module.steer_attn(5, x, rows)
    module.steer(5, x, residual, post_mix, res_mix, rows)
    assert write_calls == []
    assert launches == []
    with pytest.raises(ValueError, match="BF16 writes"):
        module.steer_attn(5, x.float(), rows)
    with pytest.raises(ValueError, match="BF16 streams"):
        module.steer(5, x, residual.float(), post_mix, res_mix, rows)
    # While a standalone CUDA graph captures, the launch is recorded even if step_active is False.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    module.steer_attn(5, x, rows)
    module.steer(5, x, residual, post_mix, res_mix, rows)
    assert len(write_calls) == 1
    assert len(launches) == 1

    # Specialized unsteered CUDA-graph capture (case 0) omits both GLP launches,
    # while steered capture (case 1) records them.
    module.capture_enabled = False
    module.steer_attn(5, x, rows)
    module.steer(5, x, residual, post_mix, res_mix, rows)
    assert len(write_calls) == 1
    assert len(launches) == 1

    module.capture_enabled = True
    module.steer_attn(5, x, rows)
    module.steer(5, x, residual, post_mix, res_mix, rows)
    assert len(write_calls) == 2
    assert len(launches) == 2
    module.capture_enabled = None


def test_an_inactive_step_does_not_finish_rank_order_parts(launches, monkeypatch):
    from spark_ds41.tilelang.collectives import RankOrderParts

    module = steering(hook_point=glp.FOLD_HOOK_POINT)
    module.step_active = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x, residual, post_mix, res_mix = _layer_outputs()
    rows = torch.zeros(3, dtype=torch.int32)
    packed = torch.stack([x, x, x])
    finished = []
    parts = RankOrderParts(packed, finish_tail=lambda: finished.append(True))
    module.steer_attn(5, parts, rows)
    module.steer(5, parts, residual, post_mix, res_mix, rows)
    assert finished == []
    assert launches == []


def test_model_state_skips_mark_rows_when_no_steered_request_is_scheduled(monkeypatch):
    from types import SimpleNamespace

    from spark_ds41.model.model_state import DeepseekV41ModelState
    from spark_ds41.tilelang import glp_rows
    from vllm.sampling_params import SamplingParams

    marked_calls = []
    uva_copies = []

    def fake_mark_rows(rows, idx_mapping, query_start_loc, marks):
        marked_calls.append((rows, idx_mapping, query_start_loc, marks))
        rows.fill_(1)

    monkeypatch.setattr(glp_rows, "mark_rows", fake_mark_rows)

    class _FakeSteeredReqs:
        def __init__(self, n: int):
            self.np = np.zeros(n, dtype=np.int32)
            self.gpu = torch.zeros(n, dtype=torch.int32)

        def copy_to_uva(self):
            uva_copies.append(self.np.copy())
            self.gpu.copy_(torch.from_numpy(self.np))
            return self.gpu

    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.rope_state = None
    state.prompt_embeds_state = None
    state.supports_mm_inputs = False
    state.ced_state = None
    state.steering = steering()
    state.steered_requests = _FakeSteeredReqs(8)
    state._steered_req_ids = set()
    state._steering_rows_dirty_len = 0
    state._ced_prompt_logprobs = set()
    state._ced_prefix_start = {}
    state._ced_recovery_prompt_end = {}
    state._ced_streaming_prefix_start = None
    state._prefill_tokens = {}
    state.disk_engram_models = ()
    state.lookback_token_ids = None

    def _new_req(req_id: str, steered: bool):
        params = (
            SamplingParams(extra_args={"weightless_steer": True})
            if steered
            else SamplingParams()
        )
        return SimpleNamespace(
            req_id=req_id,
            prefill_token_ids=None,
            sampling_params=params,
            num_computed_tokens=0,
        )

    def _batch(req_ids: list[str], idx: list[int], num_tokens_padded: int):
        return SimpleNamespace(
            req_ids=req_ids,
            num_reqs=len(req_ids),
            num_tokens_after_padding=num_tokens_padded,
            idx_mapping=torch.tensor(idx, dtype=torch.int64),
            idx_mapping_np=np.asarray(idx, dtype=np.intp),
            query_start_loc=torch.arange(len(req_ids) + 1, dtype=torch.int32) * 6,
        )

    # 1. Stock request only: zero UVA copies and zero mark_rows calls.
    state.add_request(0, _new_req("stock-0", steered=False))
    state.prepare_inputs(_batch(["stock-0"], [0], 6), None)
    assert marked_calls == []
    assert uva_copies == []
    assert state.steering.step_active is False
    assert bool((state.steering.rows == 0).all())

    # 2. Add a steered request and schedule it: mark_rows runs and marks rows dirty.
    state.add_request(2, _new_req("steered-2", steered=True))
    assert "steered-2" in state._steered_req_ids
    state.prepare_inputs(_batch(["stock-0", "steered-2"], [0, 2], 12), None)
    assert len(marked_calls) == 1
    assert len(uva_copies) == 1
    assert state.steering.step_active is True
    assert state._steering_rows_dirty_len == 12
    assert bool((state.steering.rows[:12] == 1).all())

    # 3. Next step schedules only stock-0: clears the 12 dirty rows once,
    # without mark_rows.
    state.prepare_inputs(_batch(["stock-0"], [0], 6), None)
    assert len(marked_calls) == 1
    assert len(uva_copies) == 1
    assert state.steering.step_active is False
    assert state._steering_rows_dirty_len == 0
    assert bool((state.steering.rows == 0).all())

    # 4. Subsequent unsteered step does not even need to zero rows.
    state.remove_request("steered-2")
    assert "steered-2" not in state._steered_req_ids
    state.prepare_inputs(_batch(["stock-0"], [0], 6), None)
    assert len(marked_calls) == 1
    assert len(uva_copies) == 1
    assert state.steering.step_active is False


# A real GLP file, when one is named (it is not redistributed with the tests).

REAL_FILE = os.environ.get("GLP_TEST_FILE")


@pytest.mark.skipif(not REAL_FILE, reason="GLP_TEST_FILE names no file")
def test_a_published_ds41_file_holds_only_unit_directions():
    metadata, tensors = glp.read_gguf(REAL_FILE)
    # controlvector.*: llama.cpp's control-vector header, which the reader ignores.
    assert all(
        key.startswith(("general.", "glp.", "controlvector.")) for key in metadata
    )
    assert all(name.startswith("direction.") for name in tensors)
    directions, alpha = glp.read_glp(REAL_FILE, 40, 5120)
    expected_layers = glp._layer_list(
        str(metadata["glp.layer_ids_zero_based"]), REAL_FILE
    )
    assert sorted(directions) == expected_layers
    assert alpha == pytest.approx(float(metadata["glp.alpha_default"]))
    for direction in directions.values():
        assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-5)


def test_steered_generation_defaults_apply_only_to_steered_model(monkeypatch):
    from spark_ds41.direct_io import weightless

    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", "deepseek-v4.1-flash-weightless")
    monkeypatch.setenv(
        "WEIGHTLESS_STEER_GENERATION_DEFAULTS",
        '{"temperature": 0.3, "top_p": 0.95}',
    )
    base = {"temperature": 1.0, "top_p": 1.0}
    assert weightless.sampling_defaults("deepseek-v4.1-flash", base) == {
        "temperature": 1.0,
        "top_p": 1.0,
    }
    assert weightless.sampling_defaults("deepseek-v4.1-flash-weightless", base) == {
        "temperature": 0.3,
        "top_p": 0.95,
    }


@pytest.mark.parametrize(
    "raw",
    [
        "not-json",
        "[1, 2]",
        '{"temperature": -0.1}',
        '{"top_p": 0}',
        '{"top_p": 1.5}',
        '{"unknown_key": 1}',
    ],
)
def test_invalid_steered_generation_defaults_are_refused(monkeypatch, raw):
    from spark_ds41.direct_io import weightless

    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", "deepseek-v4.1-flash-weightless")
    monkeypatch.setenv("WEIGHTLESS_STEER_GENERATION_DEFAULTS", raw)
    with pytest.raises(ValueError, match="WEIGHTLESS_STEER_GENERATION_DEFAULTS"):
        weightless.sampling_defaults("deepseek-v4.1-flash-weightless", {"temperature": 1.0})


def test_base_serving_default_sampling_params_for(monkeypatch):
    from types import SimpleNamespace

    from vllm.entrypoints.openai.chat_completion.batch_serving import (
        OpenAIServingChatBatch,
    )
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
    from vllm.entrypoints.serve.engine.serving import BaseServing

    assert issubclass(OpenAIServingChat, BaseServing)
    assert issubclass(OpenAIServingChatBatch, BaseServing)
    assert issubclass(OpenAIServingCompletion, BaseServing)
    assert issubclass(OpenAIServingResponses, BaseServing)

    monkeypatch.setenv("WEIGHTLESS_STEER_MODEL", "deepseek-v4.1-flash-weightless")
    monkeypatch.setenv(
        "WEIGHTLESS_STEER_GENERATION_DEFAULTS",
        '{"temperature": 0.3, "top_p": 0.95}',
    )
    dummy = BaseServing.__new__(BaseServing)
    dummy.default_sampling_params = {"temperature": 1.0, "top_p": 1.0}
    dummy.models = SimpleNamespace(model_name=lambda _: "deepseek-v4.1-flash")
    assert BaseServing._default_sampling_params_for(
        dummy, SimpleNamespace(model="deepseek-v4.1-flash")
    ) == {"temperature": 1.0, "top_p": 1.0}
    assert BaseServing._default_sampling_params_for(
        dummy, SimpleNamespace(model="deepseek-v4.1-flash-weightless")
    ) == {"temperature": 0.3, "top_p": 0.95}


# GLP v2 (rank-k, dir_scales, layer_scales) and GLP v4 (clamp, stream_convention,
# orientation_margin, oblique probe.*, layer_biases, grouped content_sha256,
# probe_sha256, layer-0 opt-in, alpha=0 no-op, prefix_cache_salt).


def _orthonormal_basis(seed: int, rank: int = 2, width: int = HIDDEN) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((width, rank))
    q, _ = np.linalg.qr(raw, mode="reduced")
    return q.T.astype(np.float32)  # [rank, width]


def _oblique_probes(v: np.ndarray, seed: int, gain: float = 0.5) -> np.ndarray:
    rank, width = v.shape
    v64 = v.astype(np.float64)
    rng = np.random.default_rng(seed)
    perp = rng.standard_normal((rank, width))
    perp -= (perp @ v64.T) @ v64
    perp /= np.linalg.norm(perp, axis=1, keepdims=True)
    return (v64 + gain * perp).astype(np.float32)


def _rank_tensors(
    layers: tuple[int, ...],
    rank: int = 2,
    width: int = HIDDEN,
    *,
    with_probes: bool = False,
    probe_gain: float = 0.5,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for layer in layers:
        basis = _orthonormal_basis(layer + 10, rank=rank, width=width)
        for j in range(rank):
            name = f"direction.{layer}" if j == 0 else f"direction.{layer}.{j}"
            out[name] = basis[j]
        if with_probes:
            probes = _oblique_probes(basis, seed=layer + 100, gain=probe_gain)
            for j in range(rank):
                pname = f"probe.{layer}" if j == 0 else f"probe.{layer}.{j}"
                out[pname] = probes[j]
    return out


def _grouped_sha256(tensors: dict[str, np.ndarray], layers, rank: int) -> tuple[str, str]:
    c_digest = hashlib.sha256()
    p_digest = hashlib.sha256()
    for layer in sorted(layers):
        for j in range(rank):
            name = f"direction.{layer}" if j == 0 else f"direction.{layer}.{j}"
            c_digest.update(tensors[name].astype("<f4").tobytes())
    has_probes = any(k.startswith("probe.") for k in tensors)
    if has_probes:
        for layer in sorted(layers):
            for j in range(rank):
                pname = f"probe.{layer}" if j == 0 else f"probe.{layer}.{j}"
                raw = tensors[pname].astype("<f4").tobytes()
                c_digest.update(raw)
                p_digest.update(raw)
    return c_digest.hexdigest(), p_digest.hexdigest()


def test_v2_rank_k_and_alpha_scales_load_and_compose(tmp_path, monkeypatch):
    tensors = _rank_tensors(LAYERS, rank=2, width=HIDDEN)
    content_sha, _ = _grouped_sha256(tensors, LAYERS, rank=2)
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 2,
            "glp.rank": 2,
            "glp.orthonormal": True,
            "glp.dir_scales": "1.0,0.5",
            "glp.layer_scales": "1:2.0,5:0.25",
            "glp.alpha_default": 1.5,
            "glp.content_sha256": content_sha,
        },
        tensors=tensors,
    )
    directions, alpha = glp.read_glp(path, NUM_LAYERS, HIDDEN)
    assert alpha == pytest.approx(1.5)
    assert sorted(directions) == list(LAYERS)
    for layer in LAYERS:
        assert directions[layer].shape == (2, HIDDEN)

    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.rank == 2
    assert module.directions.shape == (NUM_LAYERS, 2, HIDDEN)
    assert module.layer_alphas[1].tolist() == pytest.approx([3.0, 1.5])
    assert module.layer_alphas[2].tolist() == pytest.approx([1.5, 0.75])
    assert module.layer_alphas[5].tolist() == pytest.approx([0.375, 0.1875])
    assert module.layer_alphas[3].tolist() == pytest.approx([0.0, 0.0])


def test_v2_rank_k_validation_gates_refuse_invalid_files(tmp_path):
    good = _rank_tensors((1, 2), rank=2, width=HIDDEN)
    base_meta = {
        "glp.spec_version": 2,
        "glp.rank": 2,
        "glp.orthonormal": True,
        "glp.layer_ids_zero_based": "1,2",
    }
    # Missing glp.orthonormal
    with pytest.raises(ValueError, match="orthonormal"):
        glp.read_glp(
            glp_file(tmp_path, metadata={**base_meta, "glp.orthonormal": None}, tensors=good),
            NUM_LAYERS,
            HIDDEN,
        )
    # Non-orthonormal basis
    non_orth = dict(good)
    non_orth["direction.1.1"] = non_orth["direction.1"].copy()
    with pytest.raises(ValueError, match="not orthonormal"):
        glp.read_glp(
            glp_file(tmp_path, metadata=base_meta, tensors=non_orth),
            NUM_LAYERS,
            HIDDEN,
        )
    # Partial subspace (missing direction.2.1)
    partial = {k: v for k, v in good.items() if k != "direction.2.1"}
    with pytest.raises(ValueError, match="direction indices"):
        glp.read_glp(
            glp_file(tmp_path, metadata=base_meta, tensors=partial),
            NUM_LAYERS,
            HIDDEN,
        )
    # Wrong dir_scales length
    with pytest.raises(ValueError, match="dir_scales"):
        glp.read_glp(
            glp_file(tmp_path, metadata={**base_meta, "glp.dir_scales": "1.0"}, tensors=good),
            NUM_LAYERS,
            HIDDEN,
        )
    # Unknown layer in layer_scales
    with pytest.raises(ValueError, match="layer_scales"):
        glp.read_glp(
            glp_file(tmp_path, metadata={**base_meta, "glp.layer_scales": "7:0.5"}, tensors=good),
            NUM_LAYERS,
            HIDDEN,
        )
    # direction.1.0 is refused (must omit .0)
    bad_zero = {"direction.1.0": unit(1), "direction.1.1": _orthonormal_basis(1)[1]}
    with pytest.raises(ValueError, match="omit '.0'"):
        glp.read_glp(
            glp_file(tmp_path, metadata={**base_meta, "glp.layer_ids_zero_based": "1"}, tensors=bad_zero),
            NUM_LAYERS,
            HIDDEN,
        )


def test_v4_oblique_relu_concat_rank2_loads_validates_and_wires(tmp_path, monkeypatch):
    width = STREAMS * HIDDEN
    tensors = _rank_tensors(LAYERS, rank=2, width=width, with_probes=True, probe_gain=0.6)
    content_sha, probe_sha = _grouped_sha256(tensors, LAYERS, rank=2)
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.hook_point": glp.HOOK_POINT,
            "glp.rank": 2,
            "glp.orthonormal": True,
            "glp.alpha_default": 1.35,
            "glp.dir_scales": "1.0,0.8",
            "glp.layer_scales": "1:1.0,2:0.9,5:1.1",
            "glp.clamp": "relu",
            "glp.stream_convention": "concat",
            "glp.layer_biases": "1.0:0.15,1.1:-0.25,5.0:0.4,5.1:0.05",
            "glp.orientation_margin": "1.0:0.5,1.1:0.3,2.0:0.4,2.1:0.2,5.0:0.6,5.1:0.1",
            "glp.content_sha256": content_sha,
            "glp.probe_sha256": probe_sha,
        },
        tensors=tensors,
    )
    spec = glp.load_glp(path, NUM_LAYERS, HIDDEN, STREAMS)
    assert spec.spec_version == 4
    assert spec.rank == 2
    assert spec.width == width
    assert spec.clamp == "relu"
    assert spec.stream_convention == "concat"
    assert spec.oblique is True
    assert spec.has_biases is True
    assert spec.content_sha256 == content_sha
    assert spec.probe_sha256 == probe_sha
    assert spec.biases[1].tolist() == pytest.approx([0.15, -0.25])
    assert spec.biases[2].tolist() == pytest.approx([0.0, 0.0])
    assert spec.biases[5].tolist() == pytest.approx([0.4, 0.05])

    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.hidden_size == HIDDEN
    assert module.dir_width == width
    assert module.stream_convention == "concat"
    assert module.clamp_relu is True
    assert module.oblique is True
    assert module.steer_attn_enabled is False
    assert module.probes is not None and module.probes.shape == (NUM_LAYERS, 2, width)
    assert module.read_biases[1].tolist() == pytest.approx([0.15, -0.25])
    assert dict(module.named_parameters()) == {}
    assert module.state_dict() == {}


def test_v4_fold_hook_supports_oblique_relu_and_wires_both_sites(tmp_path, monkeypatch):
    tensors = _rank_tensors(LAYERS, rank=2, width=HIDDEN, with_probes=True)
    content_sha, _ = _grouped_sha256(tensors, LAYERS, rank=2)
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.hook_point": glp.FOLD_HOOK_POINT,
            "glp.rank": 2,
            "glp.orthonormal": True,
            "glp.alpha_default": 1.35,
            "glp.clamp": "relu",
            "glp.stream_convention": "mean",
            "glp.layer_biases": "1.0:0.1,1.1:0.2",
            "glp.orientation_margin": "1.0:0.3,1.1:0.2",
            "glp.content_sha256": content_sha,
        },
        tensors=tensors,
    )
    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.steer_attn_enabled is True
    assert module.stream_convention == "mean"
    assert module.clamp_relu is True

    steer_calls = []
    write_calls = []
    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer", lambda *a, **kw: steer_calls.append((a, kw))
    )
    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer_write", lambda *a, **kw: write_calls.append((a, kw))
    )
    x = torch.randn(3, HIDDEN).bfloat16()
    residual = torch.randn(3, STREAMS, HIDDEN).bfloat16()
    post_mix = torch.rand(3, STREAMS)
    res_mix = torch.rand(3, STREAMS, STREAMS)
    rows = torch.tensor([1, 0, 1], dtype=torch.int32)
    module.steer_attn(1, x, rows)
    module.steer(1, x, residual, post_mix, res_mix, rows)
    assert len(write_calls) == 1
    assert write_calls[0][1]["clamp_relu"] is True
    assert torch.equal(write_calls[0][1]["probe"], module.probes[1])
    assert torch.equal(write_calls[0][1]["bias"], module.read_biases[1])
    assert len(steer_calls) == 1
    assert steer_calls[0][1]["stream_convention"] == "mean"
    assert steer_calls[0][1]["clamp_relu"] is True
    assert torch.equal(steer_calls[0][1]["probe"], module.probes[1])


def test_v4_residual_hook_with_mean_stream_convention_never_steers_attn(
    tmp_path, monkeypatch
):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.hook_point": glp.HOOK_POINT,
            "glp.stream_convention": "mean",
            "glp.clamp": "none",
        },
    )
    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.mean_streams is True
    assert module.steer_attn_enabled is False
    write_calls = []
    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer_write", lambda *a, **kw: write_calls.append((a, kw))
    )
    module.steer_attn(1, torch.randn(3, HIDDEN).bfloat16(), torch.ones(3, dtype=torch.int32))
    assert write_calls == []


def test_v4_fail_closed_gates(tmp_path, caplog):
    base_v4 = {
        "glp.spec_version": 4,
        "glp.hook_point": glp.HOOK_POINT,
        "glp.layer_ids_zero_based": "1,2",
    }
    t_orth = {"direction.1": unit(1), "direction.2": unit(2)}

    # Unrecognised clamp
    with pytest.raises(ValueError, match="glp.clamp"):
        glp.load_glp(
            glp_file(tmp_path, metadata={**base_v4, "glp.clamp": "softplus"}, tensors=t_orth),
            NUM_LAYERS,
            HIDDEN,
        )
    # Unrecognised stream_convention
    with pytest.raises(ValueError, match="stream_convention"):
        glp.load_glp(
            glp_file(tmp_path, metadata={**base_v4, "glp.stream_convention": "sum"}, tensors=t_orth),
            NUM_LAYERS,
            HIDDEN,
        )
    # Width S*H without stream_convention='concat' fails closed
    t_wide = {"direction.1": unit(1, STREAMS * HIDDEN), "direction.2": unit(2, STREAMS * HIDDEN)}
    with pytest.raises(ValueError, match="stream_convention is required"):
        glp.load_glp(
            glp_file(tmp_path, metadata=base_v4, tensors=t_wide),
            NUM_LAYERS,
            HIDDEN,
            STREAMS,
        )
    # hc_fold_pre_engram + concat fails closed
    with pytest.raises(ValueError, match="incompatible"):
        glp.load_glp(
            glp_file(
                tmp_path,
                metadata={
                    **base_v4,
                    "glp.hook_point": glp.FOLD_HOOK_POINT,
                    "glp.stream_convention": "concat",
                },
                tensors=t_wide,
            ),
            NUM_LAYERS,
            HIDDEN,
            STREAMS,
        )
    # Non-positive orientation_margin fails closed
    for bad_margin in ("1:0.0", "1:-0.1"):
        with pytest.raises(ValueError, match="orientation_margin"):
            glp.load_glp(
                glp_file(
                    tmp_path,
                    metadata={**base_v4, "glp.clamp": "relu", "glp.orientation_margin": bad_margin},
                    tensors=t_orth,
                ),
                NUM_LAYERS,
                HIDDEN,
            )
    # clamp='relu' without orientation_margin warns
    with caplog.at_level("WARNING", logger=glp.logger.name):
        glp.load_glp(
            glp_file(tmp_path, metadata={**base_v4, "glp.clamp": "relu"}, tensors=t_orth),
            NUM_LAYERS,
            HIDDEN,
        )
    assert any("orientation_margin" in rec.message for rec in caplog.records)

    # Negative tau or tau with clamp='none' fails closed
    with pytest.raises(ValueError, match="clamp_tau"):
        glp.load_glp(
            glp_file(
                tmp_path,
                metadata={**base_v4, "glp.clamp": "relu", "glp.clamp_tau": -0.05},
                tensors=t_orth,
            ),
            NUM_LAYERS,
            HIDDEN,
        )
    with pytest.raises(ValueError, match="layer_taus"):
        glp.load_glp(
            glp_file(
                tmp_path,
                metadata={**base_v4, "glp.clamp": "relu", "glp.layer_taus": "1:-0.01"},
                tensors=t_orth,
            ),
            NUM_LAYERS,
            HIDDEN,
        )
    with pytest.raises(ValueError, match="require glp.clamp='relu'"):
        glp.load_glp(
            glp_file(
                tmp_path,
                metadata={**base_v4, "glp.clamp": "none", "glp.clamp_tau": 0.1},
                tensors=t_orth,
            ),
            NUM_LAYERS,
            HIDDEN,
        )

    # Mixed orthogonal / oblique file (probe missing for layer 2) fails closed
    t_mixed = dict(t_orth)
    t_mixed["probe.1"] = t_orth["direction.1"].copy()
    with pytest.raises(ValueError, match="mixed orthogonal/oblique"):
        glp.load_glp(
            glp_file(tmp_path, metadata=base_v4, tensors=t_mixed),
            NUM_LAYERS,
            HIDDEN,
        )
    # Non-biorthogonal probe fails closed (max |W V^T - I| > 1e-3)
    t_bad_biorth = dict(t_orth)
    t_bad_biorth["probe.1"] = 1.01 * t_orth["direction.1"]
    t_bad_biorth["probe.2"] = t_orth["direction.2"].copy()
    with pytest.raises(ValueError, match="not biorthogonal"):
        glp.load_glp(
            glp_file(tmp_path, metadata=base_v4, tensors=t_bad_biorth),
            NUM_LAYERS,
            HIDDEN,
        )
    # Zero probe fails closed
    t_zero_probe = dict(t_orth)
    t_zero_probe["probe.1"] = np.zeros(HIDDEN, dtype=np.float32)
    t_zero_probe["probe.2"] = t_orth["direction.2"].copy()
    with pytest.raises(ValueError, match="all-zero"):
        glp.load_glp(
            glp_file(tmp_path, metadata=base_v4, tensors=t_zero_probe),
            NUM_LAYERS,
            HIDDEN,
        )
    # Large probe norm (> 4.0) warns but still loads
    caplog.clear()
    t_large = _rank_tensors((1, 2), rank=1, width=HIDDEN, with_probes=True, probe_gain=5.0)
    with caplog.at_level("WARNING", logger=glp.logger.name):
        glp.load_glp(
            glp_file(tmp_path, metadata=base_v4, tensors=t_large),
            NUM_LAYERS,
            HIDDEN,
        )
    assert any("large probe norm" in rec.message for rec in caplog.records)

    # Orphan glp.probe_sha256 without probe.* fails closed
    with pytest.raises(ValueError, match="without any probe"):
        glp.load_glp(
            glp_file(tmp_path, metadata={**base_v4, "glp.probe_sha256": "a" * 64}, tensors=t_orth),
            NUM_LAYERS,
            HIDDEN,
        )
    # Wrong glp.probe_sha256 fails closed
    t_oblique = _rank_tensors((1, 2), rank=1, width=HIDDEN, with_probes=True)
    with pytest.raises(ValueError, match="probe_sha256"):
        glp.load_glp(
            glp_file(tmp_path, metadata={**base_v4, "glp.probe_sha256": "0" * 64}, tensors=t_oblique),
            NUM_LAYERS,
            HIDDEN,
        )
    # Rank-2 layer_biases missing direction 1 fails closed
    t_r2 = _rank_tensors((1, 2), rank=2, width=HIDDEN)
    with pytest.raises(ValueError, match="must cover all 0..1"):
        glp.load_glp(
            glp_file(
                tmp_path,
                metadata={
                    **base_v4,
                    "glp.rank": 2,
                    "glp.orthonormal": True,
                    "glp.layer_biases": "1.0:0.1",
                },
                tensors=t_r2,
            ),
            NUM_LAYERS,
            HIDDEN,
        )
    # Affine orthogonal (layer_biases without probe.*) is valid
    spec_aff = glp.load_glp(
        glp_file(
            tmp_path,
            metadata={**base_v4, "glp.layer_biases": "1:0.25"},
            tensors=t_orth,
        ),
        NUM_LAYERS,
        HIDDEN,
    )
    assert spec_aff.oblique is False
    assert spec_aff.has_biases is True
    assert spec_aff.biases[1].tolist() == pytest.approx([0.25])
    assert spec_aff.biases[2].tolist() == pytest.approx([0.0])


def test_v4_direction_zero_allowed_for_residual_stream_post_layer(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.hook_point": glp.HOOK_POINT,
            "glp.layer_ids_zero_based": "0,1",
        },
        tensors={"direction.0": unit(0), "direction.1": unit(1)},
    )
    spec = glp.load_glp(path, NUM_LAYERS, HIDDEN)
    assert sorted(spec.directions) == [0, 1]


def test_alpha_zero_is_strict_noop_contract(tmp_path, monkeypatch, launches):
    path = glp_file(tmp_path, metadata={"glp.alpha_default": 0.0})
    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.layers == frozenset()
    x = torch.randn(3, HIDDEN).bfloat16()
    residual = torch.randn(3, STREAMS, HIDDEN).bfloat16()
    post_mix = torch.rand(3, STREAMS)
    res_mix = torch.rand(3, STREAMS, STREAMS)
    module.steer(1, x, residual, post_mix, res_mix, torch.ones(3, dtype=torch.int32))
    assert launches == []


def test_v4_prefix_cache_salt_depends_on_all_behavioural_fields(tmp_path):
    tensors_a = _rank_tensors((1, 2), rank=2, width=HIDDEN, with_probes=True, probe_gain=0.4)
    tensors_b = dict(tensors_a)
    # Change only probe.1 (keep biorthogonal)
    basis_1 = np.stack([tensors_a["direction.1"], tensors_a["direction.1.1"]], axis=0)
    new_probes = _oblique_probes(basis_1, seed=999, gain=0.7)
    tensors_b["probe.1"] = new_probes[0]
    tensors_b["probe.1.1"] = new_probes[1]

    base = {
        "glp.spec_version": 4,
        "glp.hook_point": glp.HOOK_POINT,
        "glp.rank": 2,
        "glp.orthonormal": True,
        "glp.alpha_default": 1.0,
        "glp.dir_scales": "1.0,0.5",
        "glp.layer_scales": "1:1.0,2:1.0",
        "glp.layer_biases": "1.0:0.1,1.1:0.2",
        "glp.clamp": "relu",
        "glp.clamp_tau": 0.0,
        "glp.stream_convention": "mean",
        "glp.layer_ids_zero_based": "1,2",
        "glp.orientation_margin": "1.0:0.5,1.1:0.5",
    }

    def salt(meta_delta=None, tensors=tensors_a):
        meta = dict(base)
        if meta_delta:
            meta.update(meta_delta)
        p = glp_file(tmp_path, metadata=meta, tensors=tensors)
        return glp.load_glp(p, NUM_LAYERS, HIDDEN, STREAMS).prefix_cache_salt

    ref = salt()
    assert salt(tensors=tensors_b) != ref
    assert salt({"glp.alpha_default": 1.35}) != ref
    assert salt({"glp.dir_scales": "1.0,0.75"}) != ref
    assert salt({"glp.layer_scales": "1:1.0,2:0.5"}) != ref
    assert salt({"glp.layer_biases": "1.0:0.1,1.1:0.3"}) != ref
    assert salt({"glp.clamp": "none", "glp.clamp_tau": None}) != ref
    assert salt({"glp.clamp_tau": 0.05}) != ref
    assert salt({"glp.stream_convention": "per_stream"}) != ref


def test_glp_steers_layer_preserves_direct_roce_on_unsteered_graphs(monkeypatch):
    from spark_ds41.model import model as native

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    post_fold = steering(layers=(1, 5), hook_point=glp.HOOK_POINT)
    post_fold.step_active = False
    post_fold.capture_enabled = False
    assert native._glp_steers_layer(post_fold, 1, attn=False) is False
    assert native._glp_steers_layer(post_fold, 1, attn=True) is False

    post_fold.capture_enabled = True
    assert native._glp_steers_layer(post_fold, 0, attn=False) is False
    assert native._glp_steers_layer(post_fold, 1, attn=False) is True
    assert native._glp_steers_layer(post_fold, 1, attn=True) is False

    pre_engram = steering(layers=(1, 5), hook_point=glp.FOLD_HOOK_POINT)
    pre_engram.capture_enabled = True
    assert native._glp_steers_layer(pre_engram, 1, attn=True) is True
    assert native._glp_steers_layer(pre_engram, 0, attn=True) is False


def test_decoder_layer_gates_ab_ffn_and_direct_roce_ffn_per_layer(monkeypatch):
    import contextlib
    from types import SimpleNamespace

    from spark_ds41.model import model as native
    from spark_ds41.tilelang import roce_direct

    write_calls = []
    ab_calls = []
    attn_direct_seen: list[bool] = []
    ffn_direct_seen: list[bool] = []
    ffn_sp_calls: list[int] = []

    monkeypatch.setattr(
        glp.tilelang_glp, "glp_steer_write", lambda *a, **kw: write_calls.append((a, kw))
    )
    monkeypatch.setattr(
        native.kernels, "can_ab_ffn_sp", lambda sp, mhc, ffn, residual: True
    )
    monkeypatch.setattr(
        native.kernels, "mxfp8_inputs", lambda x_q: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        native.kernels,
        "sp_moe_inputs",
        lambda sp_rows, x, x_q, ffn, input_ids: contextlib.nullcontext(x),
    )

    def fake_run_ab_ffn_sp(
        sp_rows,
        x,
        residual,
        post_mix,
        res_mix,
        attn_pre,
        mhc,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        ffn_norm_weight,
        ffn,
        input_ids,
        *,
        run_wob_half_b=None,
    ):
        ab_calls.append((sp_rows, x.shape, run_wob_half_b))
        return x, residual, post_mix, res_mix, attn_pre

    monkeypatch.setattr(native.kernels, "run_ab_ffn_sp", fake_run_ab_ffn_sp)

    class _StubMHC:
        supports_direct_roce = True

        def pre(self, residual, *args, **kwargs):
            tokens = residual.shape[0]
            x_out = residual[:, 0, :].contiguous()
            post_mix = torch.ones(tokens, STREAMS)
            res_mix = torch.eye(STREAMS).unsqueeze(0).expand(tokens, -1, -1).contiguous()
            return residual, post_mix, res_mix, x_out, x_out, None

        def post_pre(self, x, residual, post_mix, res_mix, *args, **kwargs):
            return residual, post_mix, res_mix, x, x, None

    def stub_attn(positions, x, kv_cache):
        attn_direct_seen.append(roce_direct.is_direct_roce_allowed())
        return x

    def stub_ffn(x, input_ids, *, reduce_scatter_rows=None):
        if reduce_scatter_rows is not None:
            ffn_sp_calls.append(reduce_scatter_rows)
        else:
            ffn_direct_seen.append(roce_direct.is_direct_roce_allowed())
        return x

    layer = SimpleNamespace(
        engram=None,
        mhc=_StubMHC(),
        attn=stub_attn,
        ffn=stub_ffn,
        hc_attn_fn=None,
        hc_attn_fn_broadcast=None,
        hc_attn_scale=None,
        hc_attn_base=None,
        attn_norm=SimpleNamespace(weight=None),
        hc_ffn_fn=None,
        hc_ffn_scale=None,
        hc_ffn_base=None,
        ffn_norm=SimpleNamespace(weight=None),
    )
    sp_stub = SimpleNamespace(unreduced=False, padded_rows=12)

    def run_layer(module, layer_idx: int, *, sp_rows=None, direct_roce_ffn: bool = False):
        _, residual, _, _ = _layer_outputs(tokens=3)
        positions = torch.arange(3)
        rows = torch.ones(3, dtype=torch.int32)
        return native.DeepseekV4DecoderLayer.forward(
            layer,
            residual,
            positions,
            None,
            sp_rows=sp_rows,
            glp=module,
            layer_idx=layer_idx,
            steer_rows=rows,
            direct_roce_ffn=direct_roce_ffn,
        )

    module = steering(layers=(1, 5), hook_point=glp.FOLD_HOOK_POINT)

    # 1. Active eager step: unsteered layer 0 preserves DirectRoCE FFN and AB_FFN,
    # while steered layer 1 disables both so steer_attn runs.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    module.step_active = True
    module.capture_enabled = None

    run_layer(module, 0, sp_rows=None, direct_roce_ffn=True)
    assert attn_direct_seen[-1] is True
    assert ffn_direct_seen[-1] is True
    assert len(write_calls) == 0

    run_layer(module, 0, sp_rows=sp_stub, direct_roce_ffn=False)
    assert len(ab_calls) == 1
    assert len(ffn_sp_calls) == 0
    assert len(write_calls) == 0

    run_layer(module, 1, sp_rows=None, direct_roce_ffn=True)
    assert attn_direct_seen[-1] is False
    assert ffn_direct_seen[-1] is False
    assert len(write_calls) == 1

    run_layer(module, 1, sp_rows=sp_stub, direct_roce_ffn=False)
    assert len(ab_calls) == 1
    assert ffn_sp_calls == [12]
    assert len(write_calls) == 2

    # 2. Steered CUDA-graph capture: unsteered layer 0 keeps DirectRoCE FFN,
    # steered layer 1 disables it and records steer_attn.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    module.step_active = False
    module.capture_enabled = True

    run_layer(module, 0, sp_rows=None, direct_roce_ffn=True)
    assert attn_direct_seen[-1] is True
    assert ffn_direct_seen[-1] is True
    assert len(write_calls) == 2

    run_layer(module, 1, sp_rows=None, direct_roce_ffn=True)
    assert attn_direct_seen[-1] is False
    assert ffn_direct_seen[-1] is False
    assert len(write_calls) == 3

    # 3. Inactive eager step (step_active=False, capture_enabled=None):
    # even covered layer 1 allows both DirectRoCE FFN and AB_FFN.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    module.step_active = False
    module.capture_enabled = None

    run_layer(module, 1, sp_rows=None, direct_roce_ffn=True)
    assert attn_direct_seen[-1] is True
    assert ffn_direct_seen[-1] is True
    assert len(write_calls) == 3

    run_layer(module, 1, sp_rows=sp_stub, direct_roce_ffn=False)
    assert len(ab_calls) == 2
    assert ffn_sp_calls == [12]
    assert len(write_calls) == 3

    # 4. Unsteered specialized CUDA-graph capture (capture_enabled=False):
    # even covered layer 1 keeps DirectRoCE FFN and skips steer_attn.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    module.step_active = True
    module.capture_enabled = False

    run_layer(module, 1, sp_rows=None, direct_roce_ffn=True)
    assert attn_direct_seen[-1] is True
    assert ffn_direct_seen[-1] is True
    assert len(write_calls) == 3
