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
        ({"glp.spec_version": 2}, None, "spec_version"),
        ({"glp.spec_version": 1, "glp.hook_point": glp.FOLD_HOOK_POINT}, None, "requires glp.spec_version 3"),
        ({"glp.spec_version": 3, "glp.hook_point": glp.HOOK_POINT}, None, "requires glp.spec_version 1"),
        ({"glp.rank": 2}, None, "rank"),
        ({"glp.dir_scales": 1.0}, None, "dir_scales"),
        ({"glp.layer_scales": 1.0}, None, "layer_scales"),
        ({"glp.hook_point": None}, None, "hook_point"),
        ({"glp.hook_point": "ffn_out_pre_residual"}, None, "hook_point"),
        ({"glp.alpha_default": math.nan}, None, "alpha_default"),
        ({"glp.alpha_default": math.inf}, None, "alpha_default"),
        ({"glp.layer_ids_zero_based": "1,2,6"}, None, "disagrees"),
        ({"glp.content_sha256": "0" * 64}, None, "content_sha256"),
        ({"glp.content_sha256": ""}, None, "content_sha256"),
        ({}, {"direction.0": unit(0)}, "direction.0"),
        ({}, {f"direction.{NUM_LAYERS}": unit(9)}, "outside layers"),
        ({}, {"direction.1": unit(1, HIDDEN + 1)}, "width"),
        ({}, {"direction.1": np.full(HIDDEN, np.nan)}, "not finite"),
        ({}, {"direction.1": 2 * unit(1)}, "norm"),
        ({}, {"bias.1": unit(1)}, "not a direction"),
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


def test_reader_reads_the_clamp_and_tau(tmp_path, monkeypatch):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.clamp_tau": 0.25,
        },
    )
    _, _, _, info = glp._read_glp(path, NUM_LAYERS, HIDDEN)
    assert info["clamp"] == "relu"
    assert info["clamp_tau"] == 0.25
    steer(monkeypatch, path)
    module = glp.glp_steering(NUM_LAYERS, HIDDEN, STREAMS, MAX_TOKENS)
    assert module.clamp is True
    assert module.tau.item() == pytest.approx(0.25)


def test_reader_defaults_tau_to_zero_under_clamp(tmp_path):
    path = glp_file(
        tmp_path, metadata={"glp.spec_version": 4, "glp.clamp": "relu"}
    )
    _, _, _, info = glp._read_glp(path, NUM_LAYERS, HIDDEN)
    assert info["clamp_tau"] == 0.0


def test_an_unclamped_file_reads_no_clamp(tmp_path):
    _, _, _, info = glp._read_glp(glp_file(tmp_path), NUM_LAYERS, HIDDEN)
    assert info["clamp"] is None
    assert info["clamp_tau"] is None


def test_reader_refuses_a_clamp_it_does_not_implement(tmp_path):
    path = glp_file(
        tmp_path, metadata={"glp.spec_version": 4, "glp.clamp": "hard"}
    )
    with pytest.raises(ValueError, match="glp.clamp"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_refuses_tau_without_clamp(tmp_path):
    path = glp_file(tmp_path, metadata={"glp.clamp_tau": 0.5})
    with pytest.raises(ValueError, match="glp.clamp_tau"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_refuses_a_nonfinite_tau(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.clamp_tau": float("inf"),
        },
    )
    with pytest.raises(ValueError, match="glp.clamp_tau"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_refuses_a_negative_tau(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.clamp_tau": -0.5,
        },
    )
    with pytest.raises(ValueError, match="negative tau"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_refuses_clamp_below_spec_v4(tmp_path):
    path = glp_file(tmp_path, metadata={"glp.clamp": "relu"})
    with pytest.raises(ValueError, match="glp.clamp requires"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_clamp_none_reads_as_unclamped(tmp_path):
    path = glp_file(
        tmp_path, metadata={"glp.spec_version": 4, "glp.clamp": "none"}
    )
    _, _, _, info = glp._read_glp(path, NUM_LAYERS, HIDDEN)
    assert info["clamp"] is None
    assert info["clamp_tau"] is None


def test_reader_refuses_a_bool_tau(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.clamp_tau": True,
        },
    )
    with pytest.raises(ValueError, match="glp.clamp_tau"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_refuses_an_unimplemented_v4_feature(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.stream_convention": "mean",
        },
    )
    with pytest.raises(ValueError, match="glp.stream_convention"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_a_v4_fold_file_with_clamp_reads(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.hook_point": glp.FOLD_HOOK_POINT,
            "glp.clamp": "relu",
            "glp.clamp_tau": 0.1,
        },
    )
    _, _, _, info = glp._read_glp(path, NUM_LAYERS, HIDDEN)
    assert info["clamp"] == "relu"
    assert info["clamp_tau"] == 0.1


def test_reader_refuses_a_nonpositive_orientation_margin(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.orientation_margin": "1:0.42,2:0.0,5:0.31",
        },
    )
    with pytest.raises(ValueError, match="orientation_margin"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_accepts_positive_orientation_margins(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.orientation_margin": "1:0.42,2:0.17,5:0.31",
        },
    )
    _, _, _, info = glp._read_glp(path, NUM_LAYERS, HIDDEN)
    assert info["clamp"] == "relu"


def test_reader_refuses_a_malformed_orientation_margin(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.orientation_margin": "1:wide,2:0.17",
        },
    )
    with pytest.raises(ValueError, match="orientation_margin"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_refuses_misshapen_orientation_margin_entries(tmp_path):
    for recorded in ("garbage:0.1", "1:2:0.1", "0.1", ":0.1", "1:"):
        path = glp_file(
            tmp_path,
            metadata={
                "glp.spec_version": 4,
                "glp.clamp": "relu",
                "glp.orientation_margin": recorded,
            },
        )
        with pytest.raises(ValueError, match="orientation_margin"):
            glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_reader_accepts_a_rank_form_orientation_margin(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.orientation_margin": "3.0:0.25,3.1:0.31",
        },
    )
    _, _, _, info = glp._read_glp(path, NUM_LAYERS, HIDDEN)
    assert info["clamp"] == "relu"


def test_reader_refuses_an_orphan_probe_sha256(tmp_path):
    path = glp_file(
        tmp_path,
        metadata={
            "glp.spec_version": 4,
            "glp.clamp": "relu",
            "glp.probe_sha256": "ab" * 32,
        },
    )
    with pytest.raises(ValueError, match="probe_sha256"):
        glp._read_glp(path, NUM_LAYERS, HIDDEN)


def test_a_clamped_module_hands_tau_and_clamp_to_the_kernels(launches):
    directions = torch.zeros(NUM_LAYERS, WIDE)
    for layer in LAYERS:
        directions[layer] = torch.from_numpy(unit(layer, WIDE))
    module = glp.GLPSteering(
        directions, 0.75, STREAMS, list(LAYERS), MAX_TOKENS, clamp_tau=0.5
    )
    assert module.clamp is True
    x, residual, post_mix, res_mix = _layer_outputs()
    rows = torch.tensor([0, 1, 0], dtype=torch.int32)
    module.steer(5, x, residual, post_mix, res_mix, rows)
    (kwargs,) = launches.kwargs
    assert kwargs == {"tau": module.tau, "clamp": True}
    assert module.tau.item() == pytest.approx(0.5)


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


class _Calls(list):
    """A list of positional call tuples that also carries the kwargs."""


@pytest.fixture
def launches(monkeypatch):
    calls = _Calls()
    calls.kwargs = []

    def record(*args, **kwargs):
        calls.append(args)
        calls.kwargs.append(kwargs)

    monkeypatch.setattr(glp.tilelang_glp, "glp_steer", record)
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
        glp.tilelang_glp,
        "declare",
        lambda *shape, **kwargs: declared.append((shape, kwargs)),
    )
    monkeypatch.setattr(glp.sp_prefill, "unreduced_enabled", lambda: unreduced)
    monkeypatch.setattr(
        vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 4
    )
    steering().declare_kernels()
    assert declared == [((STREAMS, WIDE, worlds), {"clamp": False})]

    declared_fold = []
    monkeypatch.setattr(
        glp.tilelang_glp,
        "declare",
        lambda *shape, **kwargs: declared_fold.append((shape, kwargs)),
    )
    steering(hook_point=glp.FOLD_HOOK_POINT).declare_kernels()
    assert declared_fold == [
        ((STREAMS, WIDE, worlds), {"mean_streams": True, "clamp": False})
    ]


def test_fold_hook_steers_both_attention_write_and_stream_mean_fold(
    monkeypatch, launches
):
    from spark_ds41.tilelang.collectives import RankOrderParts

    write_calls = []
    write_kwargs = []

    def record_write(*args, **kwargs):
        write_calls.append(args)
        write_kwargs.append(kwargs)

    monkeypatch.setattr(glp.tilelang_glp, "glp_steer_write", record_write)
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
    (attn_kwargs,) = write_kwargs
    assert attn_kwargs == {"tau": fold_module.tau, "clamp": False}

    packed = torch.stack([x, x, x])
    fold_module.steer_attn(1, RankOrderParts(packed), rows)
    assert write_calls[-1][0] is packed

    fold_module.steer(5, x, residual, post_mix, res_mix, rows)
    assert launches[-1][-1] is True


def test_steer_attn_validates_write_and_row_shapes(monkeypatch):
    write_calls = []
    write_kwargs = []

    def record_write(*args, **kwargs):
        write_calls.append(args)
        write_kwargs.append(kwargs)

    monkeypatch.setattr(glp.tilelang_glp, "glp_steer_write", record_write)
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

    monkeypatch.setattr(
        native,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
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
    write_kwargs = []

    def record_write(*args, **kwargs):
        write_calls.append(args)
        write_kwargs.append(kwargs)

    monkeypatch.setattr(glp.tilelang_glp, "glp_steer_write", record_write)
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
    dummy = SimpleNamespace(default_sampling_params={"temperature": 1.0, "top_p": 1.0})
    assert BaseServing._default_sampling_params_for(
        dummy, SimpleNamespace(model="deepseek-v4.1-flash")
    ) == {"temperature": 1.0, "top_p": 1.0}
    assert BaseServing._default_sampling_params_for(
        dummy, SimpleNamespace(model="deepseek-v4.1-flash-weightless")
    ) == {"temperature": 0.3, "top_p": 0.95}
