# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The direct loader's reads and copies on a GPU: O_DIRECT input only, final
destinations, padding and neighbours untouched, bounded alignment and scratch,
ownership of retained views, failures without buffered retries, and the loader's
routing into CUDA parameters with the bytes of a Torch copy.

O_DIRECT needs a real filesystem (not tmpfs or overlayfs): the checkpoints are
written under DIRECT_IO_TEST_DIR, /cache/direct-io-test by default (the fleet's
cache mount). Needs the native helper's build tools (direct_io/_native.py).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from array import array
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm.config.load import LoadConfig
from spark_ds41.direct_io import direct_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from spark_ds41.direct_io import (
    DirectWeightSession,
    capabilities,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from spark_ds41.direct_io.weight_transfer import (
    copy_weight,
    get_file_tensor_source,
    weight_transfer,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

RING_BYTES = 16 << 20
METADATA_SCRATCH_BYTES = 64 << 10


@pytest.fixture
def tmp_path():
    """A fresh directory where O_DIRECT works, in place of pytest's tmp_path."""
    root = Path(os.environ.get("DIRECT_IO_TEST_DIR", "/cache/direct-io-test"))
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=root))
    yield path
    shutil.rmtree(path)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tp_column_slices_preserve_padding_and_expand_bf16(
    tmp_path, rank, padded, dtype
):
    """TP rows must read the selected columns without overwriting row padding."""
    expected = torch.arange(2 * 128 * 256, dtype=torch.float32).to(torch.bfloat16)
    expected = expected.reshape(2, 128, 256)
    path = tmp_path / "tp.safetensors"
    save_file({"weight": expected}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["weight"][
            :, :, rank * 128 : (rank + 1) * 128
        ]
        backing = torch.full(
            (2, 128, 130 if padded else 128), -17.0, dtype=dtype, device="cuda"
        )
        target = backing[:, :, 1:-1] if padded else backing
        assert session(target, source)
        stats = session.stats()
        assert stats["strided_copy_bytes"] == source.nbytes
        assert stats["reads"] < 8
        assert stats["descriptors"] == 2
    torch.testing.assert_close(
        target.cpu(),
        expected[:, :, rank * 128 : (rank + 1) * 128].to(dtype),
        rtol=0,
        atol=0,
    )
    if padded:
        assert torch.all(backing[:, :, 0] == -17)
        assert torch.all(backing[:, :, -1] == -17)


def test_transform_materialization_owns_values_after_session_close(tmp_path):
    expected = torch.arange(4096, dtype=torch.float32).reshape(32, 128)
    path = tmp_path / "transform.safetensors"
    save_file({"weight": expected}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["weight"][:, 64:]
        actual = session.materialize(source)
    path.unlink()
    torch.testing.assert_close(actual.cpu(), expected[:, 64:], rtol=0, atol=0)


@pytest.mark.parametrize("offset", [0, 4103, 2**32 + 4103])
def test_ring_reads_exact_bytes_with_large_file_offsets(tmp_path, offset):
    path = tmp_path / "payload"
    expected = bytes(range(256)) * 65537
    with path.open("wb") as output:
        output.seek(offset)
        output.write(expected)
    with DirectWeightSession() as session:
        backing = torch.full(
            (len(expected) + 514,), 199, device="cuda", dtype=torch.uint8
        )
        target = backing[257:-257]
        record = (offset, len(expected), target.data_ptr(), 0, 1, 0, 0)
        with (
            path.open("rb") as buffered,
            pytest.raises(RuntimeError, match="requires O_DIRECT"),
        ):
            session._execute(array("Q", (buffered.fileno(), *record)))
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            session._execute(array("Q", (fd, *record)))
        finally:
            os.close(fd)
        stats = session.stats()
        assert stats["scratch_bytes"] == RING_BYTES + METADATA_SCRATCH_BYTES
        assert stats["bounced_bytes"] == len(expected)
    path.unlink()
    assert target.cpu().numpy().tobytes() == expected
    assert torch.all(backing[:257] == 199)
    assert torch.all(backing[-257:] == 199)


def test_descriptor_views_read_the_selected_source_into_fused_parameters(tmp_path):
    path = tmp_path / "model.safetensors"
    expected = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64)
    save_file({"layer.weight": expected, "layer.scale": torch.tensor(2.0)}, path)
    with DirectWeightSession() as session:
        sources = dict(
            session.weights([path], needs_values=lambda entry: entry.shape == ())
        )
        assert sources["layer.weight"].device.type == "meta"
        assert sources["layer.scale"].item() == 2
        destination = torch.full((128, 64), -1.0, device="cuda")
        assert session(destination[64:], sources["layer.weight"][32:96])
        with pytest.raises(
            NotImplementedError, match="unsupported data transformation"
        ):
            session(destination, sources["layer.weight"] + 1)
        sources["layer.weight"].add_(1)
        with pytest.raises(NotImplementedError, match="explicit transform"):
            session(destination, sources["layer.weight"])
    torch.testing.assert_close(destination[64:].cpu(), expected[32:96])
    torch.testing.assert_close(destination[:64].cpu(), torch.full((64, 64), -1.0))


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e8m0fnu])
def test_mxfp4_tp_shards_preserve_packed_bytes_and_exponents(tmp_path, tp_size, dtype):
    """Signed FP4 payloads and E8M0 views must not undergo numeric FP8 casts."""
    bits = torch.arange(256, dtype=torch.uint8).repeat(64).reshape(256, 64)
    path = tmp_path / "packed.safetensors"
    save_file({"weight": bits.view(dtype)}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["weight"]
        if dtype == torch.float8_e8m0fnu:
            source = source.view(torch.uint8)
        width = bits.shape[1] // tp_size
        targets = []
        for rank in range(tp_size):
            shard = source[:, rank * width : (rank + 1) * width]
            target = torch.empty(shard.shape, dtype=torch.uint8, device="cuda")
            session(target, shard)
            targets.append(target)
        with pytest.raises(
            NotImplementedError, match="unsupported data transformation"
        ):
            session(targets[0], source[:, :width].to(torch.float32))
        session.flush()
        assert session.stats()["transform_scratch_bytes"] == 0
    assert torch.equal(torch.cat([t.cpu() for t in targets], dim=1), bits)


def test_truncated_direct_input_fails_without_buffered_retry(tmp_path):
    path = tmp_path / "short"
    path.write_bytes(bytes(4096))
    with DirectWeightSession() as session:
        target = torch.empty(8192, device="cuda", dtype=torch.uint8)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            with pytest.raises(RuntimeError, match="file range"):
                session._execute(
                    array("Q", (fd, 0, 8192, target.data_ptr(), 0, 1, 0, 0))
                )
        finally:
            os.close(fd)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_dtype_conversion_reuses_bounded_gpu_scratch(tmp_path, dtype):
    path = tmp_path / "model.safetensors"
    expected = torch.arange((8 << 20) + 128, dtype=torch.float32) / 1024
    save_file({"weight": expected}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["weight"]
        target = torch.empty(source.shape, dtype=dtype, device="cuda")
        pointer = target.data_ptr()
        assert session(target, source)
        assert target.data_ptr() == pointer
        stats = session.stats()
        assert stats["transform_scratch_bytes"] == 8 << 20
        assert stats["transform_bytes"] == expected.nbytes
    torch.testing.assert_close(target.cpu(), expected.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("count", [0, 1, 48, 65536, (8 << 20) + 2])
def test_bf16_expands_in_ring_without_extra_transform_scratch(tmp_path, count):
    path = tmp_path / "model.safetensors"
    # Include every BF16 bit pattern, including signed zeros, subnormals and NaNs.
    bits = torch.arange(count, dtype=torch.int32).to(torch.int16)
    expected = bits.view(torch.bfloat16)
    save_file({"A_log": expected}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["A_log"]
        backing = torch.full((count + 130,), -17.0, device="cuda")
        target = backing[65 : 65 + count]
        pointer = target.data_ptr()
        assert session(target, source)
        assert target.data_ptr() == pointer
        stats = session.stats()
        assert stats["transform_scratch_bytes"] == 0
        assert stats["transform_bytes"] == 0
        assert stats["bf16_expansion_bytes"] == expected.nbytes
    actual = backing.cpu()
    torch.testing.assert_close(actual[:65], torch.full((65,), -17.0))
    torch.testing.assert_close(actual[-65:], torch.full((65,), -17.0))
    assert torch.equal(
        actual[65 : 65 + count].view(torch.int32), bits.to(torch.int32) << 16
    )


def test_batch_reorders_disjoint_destinations_and_retains_views_until_completion(
    tmp_path,
):
    path = tmp_path / "weights.safetensors"
    expected = torch.arange(1024 * 1024, dtype=torch.float32).reshape(256, -1)
    save_file({"weight": expected}, path)
    with DirectWeightSession(io_threads=4) as session:
        source = dict(session.weights([path]))["weight"]
        target = torch.full_like(expected, -1, device="cuda")
        before = session.native.direct_stats(session.reader)["reads"]
        for row in reversed(range(256)):
            session(target[row], source[row])
        assert session.native.direct_stats(session.reader)["reads"] == before
        session.flush()
        stats = session.stats()
        assert stats["batches"] == 1
        assert stats["descriptors"] == 256
        assert stats["scratch_bytes"] == RING_BYTES + METADATA_SCRATCH_BYTES
        assert stats["bounced_bytes"] == expected.nbytes
    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)


def test_batch_rejects_overlaps_before_writing_any_destination(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.ones(128)}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["weight"]
        target = torch.zeros(128, device="cuda")
        session(target, source)
        session(target[64:], source[:64])
        with pytest.raises(RuntimeError, match="overlapping batch destinations"):
            session.flush()
    assert torch.count_nonzero(target) == 0


def test_failed_batch_drains_workers_and_allows_an_independent_next_batch(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.arange(4096, dtype=torch.float32)}, path)
    with DirectWeightSession(io_threads=4) as session:
        source = dict(session.weights([path]))["weight"]
        target = torch.zeros(4096, device="cuda")
        session(target, source)
        with path.open("r+b") as file:
            file.truncate(512)
        with pytest.raises(RuntimeError, match="file range"):
            session.flush()
        replacement = tmp_path / "replacement.safetensors"
        expected = torch.arange(4096, dtype=torch.float32) + 10
        save_file({"weight": expected}, replacement)
        source = dict(session.weights([replacement]))["weight"]
        session(target, source)
        session.flush()
    torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)


def test_scalar_metadata_reads_are_coalesced_and_keep_independent_values(tmp_path):
    path = tmp_path / "scales.safetensors"
    values = {f"scale_{i:04d}": torch.tensor(float(i)) for i in range(2048)}
    save_file(values, path)
    with DirectWeightSession() as session:
        loaded = dict(session.weights([path], needs_values=lambda entry: True))
        assert session.stats()["reads"] < 10
    for name, expected in values.items():
        assert loaded[name].item() == expected.item()


def test_cpu_scale_descriptors_keep_sources_alive_and_write_in_one_batch():
    with DirectWeightSession(io_threads=4) as session:
        destination = torch.zeros(2048, device="cuda")
        for index in range(2048):
            assert session(destination[index], torch.tensor(float(index)))
        session.flush()
        stats = session.stats()
        assert stats["batches"] == 1
        assert stats["reads"] == 0
        assert stats["metadata_host_copy_bytes"] == 2048 * 4
    torch.testing.assert_close(
        destination.cpu(), torch.arange(2048, dtype=torch.float32)
    )


@pytest.mark.parametrize("io_threads", [1, 8, 16])
def test_bounce_ring_recycles_slots_without_changing_final_weights(
    tmp_path, io_threads
):
    """A payload larger than both the ring and batch chunk must survive reuse."""
    path = tmp_path / "large.safetensors"
    expected = torch.arange((18 << 20) + 129, dtype=torch.int32)
    save_file({"weight": expected}, path)
    with DirectWeightSession(io_threads=io_threads) as session:
        source = dict(session.weights([path]))["weight"]
        backing = torch.full(
            (expected.numel() + 2,), -1, device="cuda", dtype=expected.dtype
        )
        target = backing[1:-1]
        session(target, source)
        session.flush()
        stats = session.stats(flush=False)
        assert stats["bounce_buffer_bytes"] == RING_BYTES
        assert stats["scratch_bytes"] == RING_BYTES + METADATA_SCRATCH_BYTES
        assert stats["bounced_bytes"] == expected.nbytes
        assert stats["io_uring_submits"] > 0
        assert stats["max_inflight_reads"] == io_threads
        # Flush is the publication boundary, before destroying the executor.
        torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
    assert backing[0].item() == backing[-1].item() == -1


def test_preexisting_cuda_storage_survives_session_and_orders_loading_stream(
    tmp_path,
):
    """The loader must accept ordinary preexisting tensors and keep their lifetime."""
    expected = torch.arange(1 << 20, dtype=torch.int32)
    path = tmp_path / "ordinary.safetensors"
    save_file({"weight": expected}, path)
    target = torch.empty(expected.shape, dtype=expected.dtype, device="cuda")
    pointer = target.data_ptr()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), DirectWeightSession() as session:
        target.fill_(-1)
        source = dict(session.weights([path]))["weight"]
        session(target, source)
        session.flush()
        output = target.clone()
    stream.synchronize()
    path.unlink()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output.copy_(target)
    output.zero_()
    graph.replay()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    assert target.data_ptr() == pointer


def test_expandable_weights_span_cuda_mappings_and_reject_unmapped_tail(tmp_path):
    """Large ordinary weights cross mapping boundaries; reserved VA is not storage."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            import ctypes as c
            import sys
            from array import array
            import torch
            from safetensors.torch import save_file
            from spark_ds41.direct_io import DirectWeightSession

            expected = torch.arange(40 << 20, dtype=torch.uint8)
            path = sys.argv[1]
            save_file({"weight": expected}, path)
            target = torch.empty_like(expected, device="cuda")
            driver = c.CDLL("libcuda.so.1")
            base, size = c.c_uint64(), c.c_size_t()
            assert driver.cuMemGetAddressRange_v2(
                c.byref(base), c.byref(size), c.c_uint64(target.data_ptr())
            ) == 0
            assert target.nbytes > size.value - (target.data_ptr() - base.value)
            with DirectWeightSession() as session:
                source = dict(session.weights([path]))["weight"]
                session(target, source)
                session.flush()
                torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
                assert driver.cuMemGetAddressRange_v2(
                    c.byref(base), c.byref(size),
                    c.c_uint64(target.data_ptr() + target.nbytes - 1)
                ) == 0
                extent = base.value + size.value - target.data_ptr() + 1
                try:
                    session._execute(array("Q", (
                        session.files[0], 0, extent, target.data_ptr(), 0, 1, 0, 0
                    )))
                except RuntimeError as error:
                    assert "CUDA device allocation" in str(error), error
                else:
                    raise AssertionError("accepted an unmapped destination tail")
        """),
            str(tmp_path / "expandable.safetensors"),
        ],
        env={
            **os.environ,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        },
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_external_dmabuf_carveout_loads_and_rejects_out_of_bounds(
    tmp_path, monkeypatch, packed
):
    """Imported DRM dma-buf weights (display_carveout) must pass device_range
    including under CUDA 13.5 forward compatibility, while still rejecting
    out-of-bounds extents and pinned host buffers. A table to be packed lies in
    two mappings at one address, and the loader must read across the border."""
    from spark_ds41.worker import display_carveout

    if not Path(display_carveout._RM_NODE).exists():
        pytest.skip("requires /dev/nvidiactl")
    torch.cuda.set_device(0)
    monkeypatch.setattr(display_carveout, "_REQUIRED", True)
    monkeypatch.setattr(display_carveout, "_carveouts", [])
    expected = torch.arange((64 << 20) // 2, dtype=torch.int32).to(
        torch.bfloat16
    ).reshape(8192, 4096)
    path = tmp_path / "carveout.safetensors"
    save_file({"weight": expected}, path)
    try:
        target = display_carveout.allocate(
            expected.shape, expected.dtype, "cuda:0", packed=packed
        )
    except RuntimeError as exc:
        pytest.skip(f"display carve-out unavailable: {exc}")
    assert target is not None
    carve_bytes = display_carveout._carveouts[0].nbytes
    assert len(display_carveout._carveouts[0].pieces) >= 1 + packed
    try:
        with DirectWeightSession() as session:
            source = dict(session.weights([path]))["weight"]
            assert session(target, source)
            session.flush()
            torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
            with pytest.raises(RuntimeError, match="CUDA device allocation"):
                session._execute(
                    array(
                        "Q",
                        (
                            session.files[0],
                            0,
                            8192,
                            target.data_ptr() + carve_bytes - 4096,
                            0,
                            1,
                            0,
                            0,
                        ),
                    )
                )
            pinned = torch.empty(8192, dtype=torch.uint8, pin_memory=True)
            with pytest.raises(RuntimeError, match="CUDA device allocation"):
                session._execute(
                    array(
                        "Q",
                        (session.files[0], 0, 4096, pinned.data_ptr(), 0, 1, 0, 0),
                    )
                )
    finally:
        for carveout in list(display_carveout._carveouts):
            carveout.close()
        display_carveout._carveouts.clear()


def test_capabilities_report_the_attributes_the_loader_checks():
    reported = capabilities(torch.accelerator.current_device_index())
    assert set(reported) == {
        "integrated",
        "can_map_host_memory",
        "managed_memory",
        "concurrent_managed_access",
        "pageable_memory_access",
        "host_page_tables",
        "host_register_supported",
        "registered_host_pointer",
    }
    assert set(reported.values()) <= {0, 1}


class _Tiny(torch.nn.Module):
    """Parameters of the dtypes and shards a DS4.1 rank loads, with vLLM's default
    weight loader (Torch semantics for a declined copy)."""

    def __init__(self):
        super().__init__()
        self.wq = torch.nn.Parameter(
            torch.empty((64, 48), dtype=torch.bfloat16), requires_grad=False
        )
        self.norm = torch.nn.Parameter(torch.empty(48), requires_grad=False)
        self.codes = torch.nn.Parameter(
            torch.empty((32, 16), dtype=torch.uint8), requires_grad=False
        )
        self.scale = torch.nn.Parameter(torch.empty(()), requires_grad=False)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            name = name.removeprefix("model.")
            if name == "wq":
                tensor = tensor[64:]  # rank 1 of a TP2 row shard
            if name == "codes":
                tensor = tensor.view(torch.uint8)[:, 16:]
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        return loaded


def test_loaded_weights_equal_a_torch_copy(tmp_path):
    checkpoint = {
        "wq": (torch.arange(128 * 48, dtype=torch.float32) / 64).to(torch.bfloat16),
        "norm": torch.arange(48, dtype=torch.bfloat16),  # expanded to FP32
        "codes": torch.arange(32 * 32, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        "scale": torch.tensor(0.125),
    }
    checkpoint["wq"] = checkpoint["wq"].reshape(128, 48)
    checkpoint["codes"] = checkpoint["codes"].reshape(32, 32)
    save_file(checkpoint, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(checkpoint, "model.safetensors")})
    )
    loader = direct_loader.DirectModelLoader(LoadConfig(load_format="direct"))
    source = DefaultModelLoader.Source(str(tmp_path), revision=None, prefix="model.")
    with torch.device("cuda"):
        direct, reference = _Tiny(), _Tiny()
    arena = direct_loader.bind_weight_arena(
        direct, torch.device("cuda"), order13_sponge=False
    )
    assert arena is not None and arena is direct._direct_weight_arena
    for param in direct.parameters():
        assert (
            param.data.untyped_storage().data_ptr()
            == arena.untyped_storage().data_ptr()
        )
        assert (param.data.data_ptr() - arena.data_ptr()) % 256 == 0
    with (
        DirectWeightSession() as session,
        weight_transfer(session),
    ):
        loader._session = session
        assert direct.load_weights(loader._get_weights_iterator(source)) == set(
            checkpoint
        )
        session.flush()
        stats = session.stats()
        loader._session = None
    assert stats["payload_bytes"] > 0 and stats["bf16_expansion_bytes"] == 48 * 2
    reference.load_weights((name, tensor) for name, tensor in checkpoint.items())
    loaded, copied = dict(direct.named_parameters()), dict(reference.named_parameters())
    assert loaded.keys() == copied.keys()
    for name, parameter in loaded.items():
        assert parameter.dtype == copied[name].dtype and parameter.shape == copied[name].shape
        assert torch.equal(
            parameter.data.contiguous().view(-1).view(torch.uint8),
            copied[name].data.contiguous().view(-1).view(torch.uint8),
        ), name


def test_bind_weight_arena_preserves_tied_moe_and_load_view_parameters(tmp_path):
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.utils import replace_parameter

    class _DummyMoEMethod(FusedMoEMethodBase):
        @property
        def topk_indices_dtype(self):
            return None

        def create_weights(self, *args, **kwargs):
            pass

        def get_fused_moe_quant_config(self, layer):
            return None

        def apply(self, *args, **kwargs):
            return None

    class _FakeMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quant_method = _DummyMoEMethod.__new__(_DummyMoEMethod)
            self.w2_weight = torch.nn.Parameter(
                torch.empty((8, 64), dtype=torch.uint8), requires_grad=False
            )
            self.w13_weight = torch.nn.Parameter(
                torch.empty((16, 64), dtype=torch.uint8), requires_grad=False
            )

    class _ArenaModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wq = torch.nn.Parameter(
                torch.empty((64, 48), dtype=torch.bfloat16), requires_grad=False
            )
            self.tied = torch.nn.Parameter(self.wq.data[32:], requires_grad=False)
            self.fixed = torch.nn.Parameter(
                torch.full((4,), 7.0, dtype=torch.float32), requires_grad=False
            )
            self.table = torch.nn.Parameter(
                torch.empty((8, 8), dtype=torch.uint8), requires_grad=False
            )
            self.table.load_view = self.table.data
            self.vocabulary = torch.nn.Parameter(
                torch.empty((16, 128), dtype=torch.bfloat16), requires_grad=False
            )
            self.vocabulary._direct_own_storage = True
            self.experts = _FakeMoE()

    with torch.device("cuda"):
        model = _ArenaModel()
    table_storage_ptr = model.table.data.untyped_storage().data_ptr()
    buddyinfo = tmp_path / "buddyinfo"
    buddyinfo.write_text(
        "Node 0, zone   Normal      0 0 0 0 0 2 0 0 0 0 0 0 0 8\n"
    )
    sponge = direct_loader._allocate_order13_sponge(
        torch.device("cuda"),
        required_bytes=4096,
        buddyinfo_path=buddyinfo,
        page_bytes=65536,
        headroom_bytes=0,
        chunk_bytes=1 << 21,
    )
    assert len(sponge) == 2
    sponge.clear()

    arena = direct_loader.bind_weight_arena(
        model,
        torch.device("cuda"),
        order13_sponge=True,
        sponge_min_model_bytes=0,
        buddyinfo_path=buddyinfo,
        page_bytes=65536,
    )
    assert arena is not None
    arena_ptr = arena.untyped_storage().data_ptr()
    assert model.wq.data.untyped_storage().data_ptr() == arena_ptr
    assert model.tied.data.untyped_storage().data_ptr() == arena_ptr
    assert model.tied.data.data_ptr() == model.wq.data.data_ptr() + 32 * 48 * 2
    assert model.fixed.data.untyped_storage().data_ptr() == arena_ptr
    assert torch.equal(model.fixed.cpu(), torch.full((4,), 7.0))
    assert model.table.data.untyped_storage().data_ptr() == table_storage_ptr
    assert model.experts.w13_weight.data.untyped_storage().data_ptr() != arena_ptr
    assert model.experts.w2_weight.data.untyped_storage().data_ptr() != arena_ptr
    vocabulary = model.vocabulary.data
    assert vocabulary.untyped_storage().data_ptr() != arena_ptr
    assert vocabulary.untyped_storage().nbytes() == vocabulary.nbytes
    replace_parameter(
        model.experts,
        "w13_weight",
        torch.ones_like(model.experts.w13_weight.data),
    )
    assert model.experts.w13_weight.data.untyped_storage().data_ptr() != arena_ptr


def test_file_backed_tables_stay_descriptors_beside_routed_weights(tmp_path):
    table = torch.arange(64, dtype=torch.uint8).reshape(8, 8)
    weight = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    path = tmp_path / "model.safetensors"
    save_file({"layers.1.engram.embed.weight": table, "layers.1.w": weight}, path)
    loader = direct_loader.DirectModelLoader(LoadConfig(load_format="direct"))
    source = DefaultModelLoader.Source(
        str(tmp_path),
        revision=None,
        file_weight_filter=lambda name: name.endswith("engram.embed.weight"),
    )
    with (
        DirectWeightSession() as session,
        weight_transfer(session),
    ):
        loader._session = session
        loaded = dict(loader._get_weights_iterator(source))
        destination = torch.empty((4, 8), device="cuda")
        copy_weight(destination, loaded["layers.1.w"])
        session.flush()
        loader._session = None
    descriptor = get_file_tensor_source(loaded["layers.1.engram.embed.weight"])
    assert descriptor is not None and descriptor.shape == (8, 8)
    with path.open("rb") as checkpoint:
        checkpoint.seek(descriptor.offset)
        assert checkpoint.read(table.nbytes) == table.numpy().tobytes()
    torch.testing.assert_close(destination.cpu(), weight, rtol=0, atol=0)


def test_padded_2d_destinations_batch_strided_rows_and_detect_overlaps(tmp_path):
    """Column-padded 2D destinations (such as TP5/TP7/TP8 MoE w2 shards) must
    coalesce multi-row strided reads while still rejecting overlapping 2D slices."""
    expected = torch.arange(2560 * 1152, dtype=torch.int32).to(torch.uint8).reshape(
        2560, 1152
    )
    path = tmp_path / "w2.safetensors"
    save_file({"w2": expected}, path)
    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["w2"]
        backing = torch.full((2560, 160), 255, dtype=torch.uint8, device="cuda")
        assert session(backing[:, :72], source[:, :72])
        assert session(backing[:, 80:152], source[:, 72:144])
        stats = session.stats()
        assert stats["descriptors"] == 2
        assert stats["strided_copy_bytes"] == 2560 * 144
        assert stats["reads"] <= 8
    actual = backing.cpu()
    assert torch.equal(actual[:, :72], expected[:, :72])
    assert torch.equal(actual[:, 80:152], expected[:, 72:144])
    assert torch.all(actual[:, 72:80] == 255)
    assert torch.all(actual[:, 152:] == 255)

    with DirectWeightSession() as session:
        source = dict(session.weights([path]))["w2"]
        overlap_target = torch.zeros((2560, 160), dtype=torch.uint8, device="cuda")
        assert session(overlap_target[:, :80], source[:, :80])
        assert session(overlap_target[:, 64:144], source[:, 64:144])
        with pytest.raises(RuntimeError, match="overlapping batch destinations"):
            session.flush()
    assert torch.count_nonzero(overlap_target) == 0



def test_buddy_sponge_retention_buddy_cap_refresh_views_and_dummy_zeroing(tmp_path):
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )

    packed_a = torch.full((256, 64), 173, dtype=torch.uint8, device="cuda")
    packed_b = torch.full((256, 64), 42, dtype=torch.uint8, device="cuda")
    initialize_single_dummy_weight(packed_a)
    initialize_single_dummy_weight(packed_b)
    assert torch.equal(packed_a, packed_b)
    int_param = torch.full((256, 64), 173, dtype=torch.int32, device="cuda")
    initialize_single_dummy_weight(int_param)
    assert int(int_param.abs().max().item()) == 0
    del packed_a, packed_b, int_param

    # 1. Verify buddy_cap keeps >= required_bytes + reserve_high in >= 64 KiB pools
    # when high_target_bytes < required_bytes so allocations never fall into order-4 reclaim.
    buddy_4k = tmp_path / "buddy_4k"
    buddy_4k.write_text(
        "Node 0, zone   Normal   100 50 20 10  64 0 0 0 32  8 0 0 0 0\n",
        encoding="utf-8",
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before_alloc = torch.cuda.memory_allocated()
    sponge = direct_loader._allocate_order13_sponge(
        torch.device("cuda"),
        required_bytes=24 << 20,
        buddyinfo_path=buddy_4k,
        page_bytes=4096,
        headroom_bytes=0,
        chunk_bytes=2 << 20,
    )
    assert len(sponge) == 12
    sponge.clear()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() == before_alloc

    # 2. Verify retain_sponge=True + release_weight_arena_sponge + _refresh_views.
    class _WithShardView(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.empty((64, 64), dtype=torch.bfloat16, device="cuda")
            )
            self._refresh_views()

        def _refresh_views(self):
            self.shard_weight = self.weight[:32]

    m = _WithShardView()
    buddy_big = tmp_path / "buddy_big"
    buddy_big.write_text(
        "Node 0, zone   Normal   10 10 10 10  64 0 0 0 0  64 0 0 0 0\n",
        encoding="utf-8",
    )
    arena = direct_loader.bind_weight_arena(
        m,
        torch.device("cuda"),
        order13_sponge=True,
        sponge_min_model_bytes=0,
        buddyinfo_path=buddy_big,
        page_bytes=4096,
        retain_sponge=True,
    )
    assert arena is not None
    assert hasattr(m, "_direct_buddy_sponge") and len(m._direct_buddy_sponge) > 0
    held = sum(chunk.numel() * chunk.element_size() for chunk in m._direct_buddy_sponge)
    assert direct_loader.held_sponge_bytes() == held > 0
    assert (
        m.shard_weight.untyped_storage().data_ptr()
        == arena.untyped_storage().data_ptr()
    )
    direct_loader.release_weight_arena_sponge(m, torch.device("cuda"))
    assert not hasattr(m, "_direct_buddy_sponge")
    assert direct_loader.held_sponge_bytes() == 0

    # 3. Verify 4 KiB PTE overhead discounting and _trim_sponge_for_post_load
    # release/trim guards prevent 4 KiB-page post-load MemAvailable exhaustion.
    meminfo_tight = tmp_path / "meminfo_tight"
    meminfo_tight.write_text(
        f"MemAvailable: {(64 << 10)} kB\n",
        encoding="utf-8",
    )
    buddy_ample = tmp_path / "buddy_ample"
    buddy_ample.write_text(
        "Node 0, zone   Normal   0 0 0 0  512 0 0 0 0  512 0 0 0 0\n",
        encoding="utf-8",
    )
    sp_4k = direct_loader._allocate_order13_sponge(
        torch.device("cuda"),
        required_bytes=32 << 20,
        buddyinfo_path=buddy_ample,
        meminfo_path=meminfo_tight,
        page_bytes=4096,
        headroom_bytes=16 << 20,
        chunk_bytes=2 << 20,
    )
    sp_64k = direct_loader._allocate_order13_sponge(
        torch.device("cuda"),
        required_bytes=32 << 20,
        buddyinfo_path=buddy_ample,
        meminfo_path=meminfo_tight,
        page_bytes=65536,
        headroom_bytes=16 << 20,
        chunk_bytes=2 << 20,
    )
    # 64 MiB avail - 16 MiB headroom = 48 MiB; on 4 KiB kernels 48*(48/49)=47 MiB
    # -> 47-32=15 MiB (7 chunks) vs 64 KiB's 48-32=16 MiB (8 chunks).
    assert len(sp_4k) == 7 and len(sp_64k) == 8
    sp_64k.clear()

    # Trim when post-arena MemAvailable is below post_load_headroom_bytes:
    meminfo_post = tmp_path / "meminfo_post"
    meminfo_post.write_text(f"MemAvailable: {(10 << 10)} kB\n", encoding="utf-8")
    trimmed = direct_loader._trim_sponge_for_post_load(
        sp_4k,
        torch.device("cuda"),
        target_bsz=2 << 20,
        buddyinfo_path=buddy_ample,
        meminfo_path=meminfo_post,
        page_bytes=4096,
        post_load_headroom_bytes=16 << 20,
        min_high_bytes=4 << 20,
    )
    assert len(trimmed) == 4  # dropped ceil(6 MiB / 2 MiB) = 3 chunks from 7

    # Full release when remaining >= target_bsz blocks are exhausted:
    buddy_exhausted = tmp_path / "buddy_exhausted"
    buddy_exhausted.write_text(
        "Node 0, zone   Normal   0 0 0 0  64 0 0 0 0  0 0 0 0 0\n",
        encoding="utf-8",
    )
    released = direct_loader._trim_sponge_for_post_load(
        trimmed,
        torch.device("cuda"),
        target_bsz=2 << 20,
        buddyinfo_path=buddy_exhausted,
        meminfo_path=meminfo_tight,
        page_bytes=4096,
        post_load_headroom_bytes=16 << 20,
        min_high_bytes=4 << 20,
    )
    assert len(released) == 0


def test_deferred_arena_and_moe_allocations_are_zero_initialized():
    """Deferred arena and MoE storages must be zero-filled so padded TP shards
    (e.g. TP=5/7/8 w2_weight_scale) never retain uninitialized CUDA memory."""
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )

    # Poison cached allocator blocks with non-zero bytes before packing.
    poison = torch.full((4 << 20,), 0xA5, dtype=torch.uint8, device="cuda")
    del poison

    class _DummyMoEMethod(FusedMoEMethodBase):
        def create_weights(self, *args, **kwargs):
            pass

        def get_fused_moe_quant_config(self, *args, **kwargs):
            return None

    class _DummyMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quant_method = _DummyMoEMethod.__new__(_DummyMoEMethod)
            p = torch.nn.Parameter(
                torch.empty((1,), dtype=torch.uint8, device="cuda").expand(16, 128, 10),
                requires_grad=False,
            )
            p._direct_deferred_alloc = True
            self.w2_weight_scale = p

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = _DummyMoE()
            a = torch.nn.Parameter(
                torch.empty((1,), dtype=torch.uint8, device="cuda").expand(128, 1024),
                requires_grad=False,
            )
            a._direct_deferred_alloc = True
            self.dense = a

    m = _Model()
    arena = direct_loader.bind_weight_arena(
        m,
        torch.device("cuda"),
        order13_sponge=False,
        retain_sponge=False,
    )
    assert arena is not None
    assert not hasattr(m.moe.w2_weight_scale, "_direct_deferred_alloc")
    assert not hasattr(m.dense, "_direct_deferred_alloc")
    assert int(m.moe.w2_weight_scale.count_nonzero().item()) == 0
    assert int(m.dense.count_nonzero().item()) == 0
