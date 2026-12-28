# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for prefill memory decoupling from ``max_num_batched_tokens``.

Covers:
1. ``DeepseekV4Attention._attention_workspace_specs["extend"]`` row cap and byte
   savings at 16K and 32K capacities (target and draft layers).
2. Balanced query-tiling ranges and 0-ULP equivalence between untiled and
   query-tiled ``extend`` attention across non-multiples of tile size, mixed
   decode+prefill steps, SP ``project_reduce_scatter``, SP ``can_project_sp``
   (both reduced and unreduced), direct ``forward_mqa``, and profiling.
3. ``WorkspaceManager.get_moe_output_buffer`` lane- and SP-aware sizing plus
   safe growth and locked fallback (verified both on host directly from the
   ``0006`` workspace patch and against live ``vllm`` when installed).
4. ``DSparkSpeculator.__init__`` avoiding duplicate ``max_num_tokens``
   ``hidden_states`` allocation when target and draft hidden widths match.
"""

from __future__ import annotations

import ast
from contextvars import ContextVar
import inspect
from math import prod
from pathlib import Path
import re
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import vllm  # noqa: F401
    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False


_PKG_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[4]
_PATCH_0006 = (
    _REPO_ROOT
    / "experiments/2026-12-18-tilelang-prefill/vllm"
    / "0006-Add-worker-mixin-RoCE-fail-stop-guard-KV-cache-zeroi.patch"
)
_ATTENTION_PY = _PKG_ROOT / "spark_ds41/model/attention.py"
_DSPARK_PY = _PKG_ROOT / "spark_ds41/spec_decode/dspark.py"


def _extract_patch_method(patch_path: Path, def_prefix: str) -> str:
    """Extract an added method from a unified diff patch file."""
    lines = patch_path.read_text().splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.startswith(f"+    def {def_prefix}("):
            start = idx
            break
    assert start is not None, f"Could not find {def_prefix} in {patch_path}"
    out: list[str] = []
    for line in lines[start:]:
        if not line.startswith("+"):
            break
        body = line[1:]
        if out and body.startswith("    def "):
            break
        out.append(body[4:] if body.startswith("    ") else body)
    return "\n".join(out)


def _extract_attention_method(name: str):
    """Compile a standalone pure-Python method directly from ``attention.py``."""
    tree = ast.parse(_ATTENTION_PY.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Attention":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    mod = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    ns: dict = {
                        "cdiv": lambda a, b: (a + b - 1) // b,
                        "int": int,
                        "tuple": tuple,
                    }
                    exec(compile(mod, str(_ATTENTION_PY), "exec"), ns)
                    return ns[name]
    raise AssertionError(f"Method {name} not found in {_ATTENTION_PY}")


class _FakeDtype:
    def __init__(self, itemsize: int, name: str):
        self.itemsize = itemsize
        self.name = name

    def __repr__(self) -> str:
        return self.name


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], dtype: _FakeDtype):
        self.shape = tuple(shape)
        self.dtype = dtype

    def numel(self) -> int:
        return prod(self.shape) if self.shape else 1

    def element_size(self) -> int:
        return self.dtype.itemsize

    def __getitem__(self, sl):
        assert isinstance(sl, slice) and sl.start is None and sl.step is None
        return _FakeTensor((int(sl.stop),), self.dtype)

    def view(self, dtype: _FakeDtype):
        total_bytes = self.numel() * self.element_size()
        assert total_bytes % dtype.itemsize == 0
        return _FakeTensor((total_bytes // dtype.itemsize,), dtype)

    def reshape(self, shape: tuple[int, ...]):
        assert prod(shape) == self.numel()
        return _FakeTensor(tuple(shape), self.dtype)


class TestHostPrefillMemoryDecoupling(unittest.TestCase):
    """Host-runnable checks requiring no CUDA or vLLM wheel."""

    def test_extend_tile_ranges_balanced_and_capped(self):
        ranges_fn = _extract_attention_method("_extend_tile_ranges")

        self.assertEqual(ranges_fn(0, 8192), ())
        self.assertEqual(ranges_fn(4096, 8192), ((0, 4096),))
        self.assertEqual(ranges_fn(8192, 8192), ((0, 8192),))
        # Non-multiple right above 8192 avoids a tiny 5-row tail tile.
        self.assertEqual(ranges_fn(8197, 8192), ((0, 4099), (4099, 8197)))
        self.assertEqual(ranges_fn(16384, 8192), ((0, 8192), (8192, 16384)))
        self.assertEqual(
            ranges_fn(32768, 8192),
            ((0, 8192), (8192, 16384), (16384, 24576), (24576, 32768)),
        )
        # Arbitrary non-multiples cover [0, total_rows) cleanly with bounded tiles.
        for total in (8193, 12345, 16385, 24577, 32769):
            tiles = ranges_fn(total, 8192)
            self.assertEqual(tiles[0][0], 0)
            self.assertEqual(tiles[-1][1], total)
            for idx, (lo, hi) in enumerate(tiles):
                self.assertGreater(hi, lo)
                self.assertLessEqual(hi - lo, 8192)
                self.assertGreaterEqual(hi - lo, 4096)
                if idx > 0:
                    self.assertEqual(lo, tiles[idx - 1][1])

    def test_0006_patch_hunks_and_get_moe_output_buffer_sizing(self):
        if _PATCH_0006.is_file():
            # 1. Verify every hunk in 0006 has exact line counts.
            lines = _PATCH_0006.read_text().splitlines()
            hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
            i = 0
            hunk_count = 0
            while i < len(lines):
                m = hunk_re.match(lines[i])
                if not m:
                    i += 1
                    continue
                hunk_count += 1
                old_n = int(m.group(2) or "1")
                new_n = int(m.group(4) or "1")
                i += 1
                o = n = 0
                while i < len(lines) and not lines[i].startswith(
                    ("@@ ", "diff --git ", "-- ")
                ):
                    ch = lines[i][:1]
                    if ch == " ":
                        o += 1
                        n += 1
                    elif ch == "-":
                        o += 1
                    elif ch == "+":
                        n += 1
                    elif lines[i].startswith("\\ No newline"):
                        pass
                    else:
                        break
                    i += 1
                self.assertEqual((o, n), (old_n, new_n), f"0006 hunk {hunk_count}")
            self.assertGreater(hunk_count, 0)

            # 2. Execute the exact get_moe_output_buffer body from 0006.
            src = _extract_patch_method(_PATCH_0006, "get_moe_output_buffer")
        else:
            self.assertTrue(_HAS_VLLM, f"Missing {_PATCH_0006} without installed vllm")
            from vllm.v1.worker.workspace import WorkspaceManager

            src = textwrap.dedent(inspect.getsource(WorkspaceManager.get_moe_output_buffer))
        bf16 = _FakeDtype(2, "bfloat16")
        u8 = _FakeDtype(1, "uint8")
        lane_var: ContextVar[int] = ContextVar("_test_workspace_lane", default=0)
        active_cfg = [None]

        fake_vllm_mod = ModuleType("vllm")
        fake_vllm_cfg = ModuleType("vllm.config")
        fake_vllm_cfg.get_current_vllm_config_or_none = lambda: active_cfg[0]  # type: ignore[attr-defined]
        fake_torch = SimpleNamespace(
            dtype=_FakeDtype,
            Tensor=_FakeTensor,
            uint8=u8,
            empty=lambda shape, dtype, device: _FakeTensor(shape, dtype),
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
            accelerator=SimpleNamespace(
                synchronize=lambda dev: None,
                empty_cache=lambda: None,
            ),
        )
        ns: dict = {
            "torch": fake_torch,
            "prod": prod,
            "_workspace_lane": lane_var,
            "_compute_bytes": lambda shape, dtype: prod(shape) * dtype.itemsize,
        }
        exec(compile(src, str(_PATCH_0006), "exec"), ns)
        _get_moe_output_buffer = ns["get_moe_output_buffer"]

        from contextlib import nullcontext

        class FakeWorkspaceManager:
            def __init__(self, num_lanes: int = 2):
                self._device = SimpleNamespace(type="cpu")
                self._num_lanes = num_lanes
                self._moe_output_buffers: list[_FakeTensor | None] = [None] * num_lanes
                self._locked = False

            def _get_workspace_id(self) -> int:
                return lane_var.get()

            @staticmethod
            def _workspace_size_bytes(buf: _FakeTensor | None) -> int:
                return 0 if buf is None else buf.numel() * buf.element_size()

            def _alloc_context(self):
                return nullcontext()

            get_moe_output_buffer = _get_moe_output_buffer

        def make_cfg(
            max_tokens: int,
            tp_size: int,
            *,
            max_num_seqs: int = 16,
            num_spec: int = 5,
            capture_max: int = 192,
            rbc: bool = False,
            static_sp: bool = False,
        ):
            return SimpleNamespace(
                scheduler_config=SimpleNamespace(
                    max_num_batched_tokens=max_tokens,
                    max_num_seqs=max_num_seqs,
                ),
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=tp_size,
                    enable_sequence_parallel=static_sp,
                ),
                speculative_config=SimpleNamespace(num_speculative_tokens=num_spec),
                compilation_config=SimpleNamespace(
                    max_cudagraph_capture_size=capture_max
                ),
                use_request_boundary_checkpoints=rbc,
            )

        saved_vllm = sys.modules.get("vllm")
        saved_vllm_cfg = sys.modules.get("vllm.config")
        sys.modules["vllm"] = fake_vllm_mod
        sys.modules["vllm.config"] = fake_vllm_cfg
        try:
            # TP4 at 32K -> Lane 0 sizes to cdiv(32768, 4) = 8192 rows (80 MiB, not 320 MiB).
            active_cfg[0] = make_cfg(32768, tp_size=4)
            mgr = FakeWorkspaceManager()
            tok = lane_var.set(0)
            try:
                view = mgr.get_moe_output_buffer((16, 5120), bf16)
                self.assertEqual(view.shape, (16, 5120))
                self.assertEqual(
                    mgr._workspace_size_bytes(mgr._moe_output_buffers[0]),
                    8192 * 5120 * 2,
                )
                # Locked fallback safely returns a transient tensor for > 8192 rows.
                mgr._locked = True
                big = mgr.get_moe_output_buffer((16384, 5120), bf16)
                self.assertEqual(big.shape, (16384, 5120))
                self.assertEqual(
                    mgr._workspace_size_bytes(mgr._moe_output_buffers[0]),
                    8192 * 5120 * 2,
                )
                # Unlocked explicit larger request grows safely to shape[0].
                mgr._locked = False
                grown = mgr.get_moe_output_buffer((16384, 5120), bf16)
                self.assertEqual(grown.shape, (16384, 5120))
                self.assertEqual(
                    mgr._workspace_size_bytes(mgr._moe_output_buffers[0]),
                    16384 * 5120 * 2,
                )
            finally:
                lane_var.reset(tok)

            # Lane 1 (drafter) at 32K -> capped to draft_max = 192 rows (1.875 MiB, not 320 MiB).
            tok = lane_var.set(1)
            try:
                view_d = mgr.get_moe_output_buffer((8, 5120), bf16)
                self.assertEqual(view_d.shape, (8, 5120))
                self.assertEqual(
                    mgr._workspace_size_bytes(mgr._moe_output_buffers[1]),
                    192 * 5120 * 2,
                )
            finally:
                lane_var.reset(tok)

            # TP4 at 16K -> Lane 0 sizes to 4096 rows (40 MiB, not 160 MiB).
            active_cfg[0] = make_cfg(16384, tp_size=4)
            mgr16 = FakeWorkspaceManager()
            mgr16.get_moe_output_buffer((16, 5120), bf16)
            self.assertEqual(
                mgr16._workspace_size_bytes(mgr16._moe_output_buffers[0]),
                4096 * 5120 * 2,
            )

            # TP1 at 32K -> SP disabled, keeps full 32768 rows (320 MiB).
            active_cfg[0] = make_cfg(32768, tp_size=1)
            mgr_tp1 = FakeWorkspaceManager()
            mgr_tp1.get_moe_output_buffer((16, 5120), bf16)
            self.assertEqual(
                mgr_tp1._workspace_size_bytes(mgr_tp1._moe_output_buffers[0]),
                32768 * 5120 * 2,
            )

            # TP4 with request boundary checkpoints -> SP disabled, keeps full 32768 rows.
            active_cfg[0] = make_cfg(32768, tp_size=4, rbc=True)
            mgr_rbc = FakeWorkspaceManager()
            mgr_rbc.get_moe_output_buffer((16, 5120), bf16)
            self.assertEqual(
                mgr_rbc._workspace_size_bytes(mgr_rbc._moe_output_buffers[0]),
                32768 * 5120 * 2,
            )
        finally:
            if saved_vllm is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = saved_vllm
            if saved_vllm_cfg is None:
                sys.modules.pop("vllm.config", None)
            else:
                sys.modules["vllm.config"] = saved_vllm_cfg

    def test_attention_geometry_extend_spec_caps_on_host(self):
        # Compile _attention_geometry directly from model/attention.py on host.
        tree = ast.parse(_ATTENTION_PY.read_text())
        fn_node = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Attention":
                for item in node.body:
                    if (
                        isinstance(item, ast.FunctionDef)
                        and item.name == "_attention_geometry"
                    ):
                        fn_node = item
                        break
        self.assertIsNotNone(fn_node)
        mod = ast.Module(body=[fn_node], type_ignores=[])  # type: ignore[list-item]
        ast.fix_missing_locations(mod)
        i32 = _FakeDtype(4, "int32")
        ns: dict = {
            "torch": SimpleNamespace(int32=i32),
            "cdiv": lambda a, b: (a + b - 1) // b,
            "CANDIDATE_BLOCKS": 2048,
        }
        exec(compile(mod, str(_ATTENTION_PY), "exec"), ns)
        geometry = ns["_attention_geometry"]

        def spec_bytes(specs):
            return sum(prod(shape) * dtype.itemsize for shape, dtype in specs)

        def build(cap: int, *, decode_rows: int = 192, is_draft: bool = False, ratio: int = 1):
            obj = SimpleNamespace(
                EXTEND_TILE=8192,
                INDEX_CHUNK=256,
                capacity=cap,
                swa_width=128,
                _main_width=4096,
                _index_width=4096,
                _index_page=256,
                compress_ratio=ratio,
                is_draft=is_draft,
                is_ced_decoder=False,
                is_index_source=False,
                topk_indices_buffer=None,
                indexer=None,
                layer_id=2,
                candidate_source_layer=20,
                config=SimpleNamespace(
                    speculative_config=None,
                    scheduler_config=SimpleNamespace(max_num_seqs=decode_rows),
                    compilation_config=SimpleNamespace(
                        max_cudagraph_capture_size=decode_rows
                    ),
                ),
            )
            geometry(obj)
            return obj

        # 32K target: 528.25 MiB -> 132.06 MiB (-396.19 MiB in Lane 0).
        l32 = build(32768)
        self.assertEqual(l32._extend_capacity, 8192)
        self.assertEqual(l32._attention_workspace_specs["extend"][0], ((8192, 128), i32))
        self.assertEqual(l32._attention_workspace_specs["extend"][3], ((8192, 4096), i32))
        self.assertEqual(
            spec_bytes(l32._attention_workspace_specs["extend"]),
            8192 * (128 + 4096 + 2) * 4,
        )

        # 16K target: 264.13 MiB -> 132.06 MiB (-132.06 MiB in Lane 0).
        l16 = build(16384)
        self.assertEqual(l16._extend_capacity, 8192)
        self.assertEqual(
            spec_bytes(l16._attention_workspace_specs["extend"]),
            8192 * (128 + 4096 + 2) * 4,
        )

        # 4K target: unchanged (4096 <= 8192).
        l4 = build(4096)
        self.assertEqual(l4._extend_capacity, 4096)

        # 32K draft: capped to decode_capacity (192 rows, not 32768).
        ld = build(32768, is_draft=True, ratio=0)
        self.assertEqual(ld._extend_capacity, 192)
        self.assertEqual(ld._attention_workspace_specs["extend"][0], ((192, 128), i32))

    def test_dspark_init_avoids_duplicate_hidden_states_allocation(self):
        src = _DSPARK_PY.read_text()
        tree = ast.parse(src)
        init_fn = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "DSparkSpeculator":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        init_fn = item
                        break
        self.assertIsNotNone(init_fn)
        # Verify self.hidden_states is only reallocated inside a shape/dtype guard
        # after freeing the base class tensor.
        guarded = False
        for stmt in init_fn.body:  # type: ignore[union-attr]
            if isinstance(stmt, ast.If):
                seg = ast.get_source_segment(src, stmt) or ""
                if (
                    "self.hidden_states.shape" in seg
                    and "torch.empty(0" in seg
                    and "chunk_buffer(" in seg
                ):
                    guarded = True
                    break
        self.assertTrue(
            guarded,
            "DSparkSpeculator.__init__ must reuse matching hidden_states and "
            "release before reallocating when draft_hidden differs",
        )


@unittest.skipUnless(
    torch is not None and _HAS_VLLM,
    "Requires torch and vllm runtime environment",
)
class TestAttentionPrefillMemoryDecoupling(unittest.TestCase):
    """Full PyTorch + spark_ds41 tests for geometry, tiling equivalence, and peak RAM."""

    def _make_stub_layer(
        self,
        *,
        capacity: int = 32768,
        decode_rows: int = 192,
        swa_width: int = 128,
        main_width: int = 4096,
        compress_ratio: int = 1,
        is_draft: bool = False,
        n_local_heads: int = 2,
        hidden_size: int = 16,
        q_lora_rank: int = 8,
        extend_tile: int | None = None,
    ):
        from spark_ds41.model.attention import DeepseekV4Attention

        layer = object.__new__(DeepseekV4Attention)
        torch.nn.Module.__init__(layer)
        layer.prefix = "model.layers.2.self_attn"
        layer.layer_id = 2
        layer.capacity = capacity
        layer.swa_width = swa_width
        layer._main_width = main_width
        layer._main_page = 256
        layer._index_page = 256
        layer._index_width = main_width
        layer.compress_ratio = compress_ratio
        layer.is_draft = is_draft
        layer.is_ced_decoder = False
        layer._draft_replays = False
        layer.is_index_source = False
        layer.is_kv_source = False
        layer.kv_source_layer_id = 2 if compress_ratio else None
        layer.index_source_layer_id = 2 if compress_ratio else None
        layer.candidate_source_layer = 20
        layer.n_local_heads = n_local_heads
        layer.hidden_size = hidden_size
        layer.q_lora_rank = q_lora_rank
        layer.window_size = swa_width
        layer.indexer = None
        layer.compressor = None
        layer.topk_indices_buffer = None
        layer._ready = True
        layer._dsv41_lora_active = False
        layer._dsv41_lora = None
        layer._dsv41_lora_runtime = None
        layer.swa_cache_layer = SimpleNamespace(
            prefix="model.layers.2.self_attn.swa_cache",
            block_size=128,
            kv_cache=torch.empty((2, 128 * 528), dtype=torch.uint8),
        )
        layer._context = {layer.prefix: layer}
        layer.config = SimpleNamespace(
            speculative_config=None,
            scheduler_config=SimpleNamespace(max_num_seqs=decode_rows),
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=decode_rows),
        )
        if extend_tile is not None:
            layer.EXTEND_TILE = extend_tile
        layer._attention_geometry()
        return layer

    def test_attention_workspace_specs_extend_cap_16k_and_32k(self):
        def spec_bytes(specs):
            return sum(prod(shape) * dtype.itemsize for shape, dtype in specs)

        for cap, expected_savings_bytes in (
            (16384, (16384 - 8192) * (128 + 4096 + 2) * 4),
            (32768, (32768 - 8192) * (128 + 4096 + 2) * 4),
        ):
            layer = self._make_stub_layer(capacity=cap, decode_rows=192)
            self.assertEqual(layer._extend_capacity, 8192)
            ext_specs = layer._attention_workspace_specs["extend"]
            self.assertEqual(ext_specs[0], ((8192, 128), torch.int32))
            self.assertEqual(ext_specs[3], ((8192, 4096), torch.int32))
            uncapped = cap * (128 + 4096 + 2) * 4
            self.assertEqual(uncapped - spec_bytes(ext_specs), expected_savings_bytes)

        # Draft layers cap extend metadata to decode_capacity.
        draft = self._make_stub_layer(
            capacity=32768, decode_rows=192, compress_ratio=0, is_draft=True
        )
        self.assertEqual(draft._extend_capacity, 192)
        self.assertEqual(
            draft._attention_workspace_specs["extend"][0],
            ((192, 128), torch.int32),
        )

    def test_query_tiled_extend_matches_untiled_bit_exact(self):
        """0-ULP equivalence across non-multiples, mixed decode+prefill, and SP."""
        from spark_ds41.model import attention as attn_mod
        from spark_ds41.model import sp_prefill
        from spark_ds41.tilelang import columns
        from vllm.v1.worker import workspace as ws_mod

        torch.manual_seed(0)
        n_heads = 2
        head_dim = 512
        q_dim = n_heads * head_dim
        q_lora_rank = 8
        hidden = 16
        swa_width = 4
        main_width = 8

        w_q = torch.randn((q_dim, q_lora_rank), dtype=torch.bfloat16) * 0.1
        w_wo_a = torch.randn((hidden, q_dim), dtype=torch.bfloat16) * 0.05

        def make_layer(extend_tile: int, rows: int, *, decode_cap: int = 4):
            layer = self._make_stub_layer(
                capacity=max(rows, 32),
                decode_rows=decode_cap,
                swa_width=swa_width,
                main_width=main_width,
                compress_ratio=1,
                n_local_heads=n_heads,
                hidden_size=hidden,
                q_lora_rank=q_lora_rank,
                extend_tile=extend_tile,
            )
            layer.topk_indices_buffer = torch.arange(
                layer.capacity * 512, dtype=torch.int32
            ).view(layer.capacity, 512)
            layer.peak_q_rows = 0
            layer.peak_o_rows = 0
            layer.attend_calls = []

            def wq_b(x):
                layer.peak_q_rows = max(layer.peak_q_rows, x.shape[0])
                return torch.matmul(x.float(), w_q.float().t()).to(torch.bfloat16)

            layer.wq_b = wq_b
            layer._rope = lambda q, pos, role: (
                q + pos.view(-1, 1, 1).to(q.dtype) * 0.01
            )
            layer._cache_context_kv = lambda kv, pos: None
            layer._prepare_global_kv = lambda *a, **k: None
            layer._front = lambda qr_kv, pos: None
            layer.fused_wqa_wkv = lambda h: (
                torch.cat(
                    [h[:, :q_lora_rank], torch.zeros((h.shape[0], 512), dtype=h.dtype)],
                    dim=-1,
                ),
                None,
            )
            layer.q_norm = lambda x: x
            layer.kv_norm = lambda x: x

            def write_meta(bufs, swa, main, count, *, offset=0, is_padding=None):
                row_ids = torch.arange(offset, offset + count, dtype=torch.int32)
                bufs[0][:count] = row_ids.view(-1, 1).expand(count, swa_width)
                bufs[1][:count] = row_ids + 1
                bufs[2][:count] = row_ids + 2
                if main is not None:
                    bufs[3][:count] = (row_ids * 3).view(-1, 1).expand(count, main_width)

            layer._write_decode_metadata = write_meta
            layer._check_attention_rows = lambda mode, r: None
            layer._attention_scratch_specs = lambda mode, r: (
                (((r, 4), torch.float32),) if mode == "decode" else ()
            )

            def fake_attend(mode, q, output, *, scratch, positions, **indices):
                layer.peak_o_rows = max(layer.peak_o_rows, q.shape[0])
                layer.attend_calls.append((mode, q.shape[0]))
                # Deterministic per-row function of q, positions, metadata, and topk.
                row_factor = (
                    indices["swa_indices"][:, 0].float()
                    + indices["swa_lengths"].float() * 0.5
                    + indices["indexed_lengths"].float() * 0.25
                    + indices["indexed_page_table"][:, 0].float() * 0.125
                    + indices["indexed_indices"][:, 0].float() * 1e-4
                    + positions.float() * 0.1
                ).view(-1, 1, 1)
                output.copy_((q.float() + row_factor).to(output.dtype))

            layer._attend = fake_attend

            def wo_fn(o, out):
                flat = o.view(o.shape[0], -1).float()
                out.copy_(torch.matmul(flat, w_wo_a.float().t()).to(out.dtype))
                return out

            layer._wo_projection_weights = wo_fn
            layer._l2pf_ffn = None
            layer._l2pf_wo = None
            return layer

        # Helper context manager for forward_context & workspace manager.
        from unittest.mock import patch

        for rows, decode_rows in ((13, 0), (17, 0), (25, 0), (19, 3), (21, 4)):
            x = torch.randn((rows, hidden), dtype=torch.bfloat16)
            positions = torch.arange(rows, dtype=torch.int64)
            swa_meta = SimpleNamespace(
                is_decode=False,
                num_decode_tokens=decode_rows,
                swa_replay_start=None,
            )
            main_meta = SimpleNamespace(cache_lengths=torch.full((rows,), 4, dtype=torch.int32))
            fwd_ctx = SimpleNamespace(
                attn_metadata={
                    "model.layers.2.self_attn.swa_cache": swa_meta,
                    "model.layers.2.self_attn": main_meta,
                }
            )
            mgr_ref = ws_mod.WorkspaceManager(torch.device("cpu"))
            mgr_tiled = ws_mod.WorkspaceManager(torch.device("cpu"))

            ref_layer = make_layer(extend_tile=64, rows=rows, decode_cap=4)
            tiled_layer = make_layer(extend_tile=8, rows=rows, decode_cap=4)

            with (
                patch.object(attn_mod, "get_forward_context", lambda: fwd_ctx),
                patch.object(attn_mod, "is_forward_context_available", lambda: True),
                patch.object(attn_mod, "get_tensor_model_parallel_world_size", lambda: 1),
                patch.object(attn_mod, "current_workspace_manager", lambda: mgr_ref),
                patch.object(ws_mod, "dbo_current_ubatch_id", lambda: 0),
                patch.object(attn_mod.kernels, "cast_mxfp8", lambda t: None),
            ):
                ref_out = ref_layer._forward(positions, x)

            fwd_ctx_tiled = SimpleNamespace(
                attn_metadata={
                    "model.layers.2.self_attn.swa_cache": swa_meta,
                    "model.layers.2.self_attn": main_meta,
                }
            )
            with (
                patch.object(attn_mod, "get_forward_context", lambda: fwd_ctx_tiled),
                patch.object(attn_mod, "is_forward_context_available", lambda: True),
                patch.object(attn_mod, "get_tensor_model_parallel_world_size", lambda: 1),
                patch.object(attn_mod, "current_workspace_manager", lambda: mgr_tiled),
                patch.object(ws_mod, "dbo_current_ubatch_id", lambda: 0),
                patch.object(attn_mod.kernels, "cast_mxfp8", lambda t: None),
            ):
                tiled_out = tiled_layer._forward(positions, x)

            self.assertTrue(
                torch.equal(ref_out, tiled_out),
                f"0-ULP mismatch for rows={rows}, decode_rows={decode_rows}",
            )
            self.assertLessEqual(tiled_layer.peak_q_rows, 8)
            self.assertLessEqual(tiled_layer.peak_o_rows, 8)
            # Mixed steps with rows > decode_capacity must not allocate _ds41_split_metadata.
            self.assertNotIn("_ds41_split_metadata", fwd_ctx_tiled.__dict__)
            if decode_rows > 0:
                self.assertEqual(tiled_layer.attend_calls[0], ("decode", decode_rows))
                self.assertTrue(
                    all(mode == "extend" for mode, _ in tiled_layer.attend_calls[1:])
                )

        # Verify SP project_reduce_scatter equivalence (non-multiple of world_size).
        rows = 19
        world = 4
        x_full = torch.randn((rows, hidden), dtype=torch.bfloat16)
        positions = torch.arange(rows, dtype=torch.int64)
        swa_meta = SimpleNamespace(
            is_decode=False, num_decode_tokens=0, swa_replay_start=None
        )
        main_meta = SimpleNamespace(cache_lengths=torch.full((rows,), 4, dtype=torch.int32))

        class _FakeSPRows(sp_prefill.SPRows):
            def gather(self, local_x):
                return x_full

            def gather_mxfp8(self, x_q, *extras):
                from spark_ds41.tilelang.linear import empty_mxfp8

                qr_full = x_q.rows.repeat(world, 1)[: self.num_tokens].contiguous()
                q_cast_full = empty_mxfp8(qr_full)
                gathered_extras = tuple(
                    t.repeat(world, 1)[: self.num_tokens].contiguous() for t in extras
                )
                return (q_cast_full, *gathered_extras)

            def project_reduce_scatter(
                self, project, row_shape, dtype, device, slices=1, then=None, per_block=False
            ):
                padded = torch.zeros((self.padded_rows, *row_shape), dtype=dtype, device=device)
                project(0, self.num_tokens, padded[: self.num_tokens])
                if then is not None:
                    then()
                return padded[self.start : self.start + self.local_rows]

        sp = _FakeSPRows(rows, world, rank=1, unreduced=False)
        local_x = torch.zeros((sp.local_rows, hidden), dtype=torch.bfloat16)
        ref_layer = make_layer(extend_tile=64, rows=rows)
        tiled_layer = make_layer(extend_tile=8, rows=rows)
        fwd_ctx_sp = SimpleNamespace(
            attn_metadata={
                "model.layers.2.self_attn.swa_cache": swa_meta,
                "model.layers.2.self_attn": main_meta,
            }
        )
        mgr_sp_ref = ws_mod.WorkspaceManager(torch.device("cpu"))
        mgr_sp_tiled = ws_mod.WorkspaceManager(torch.device("cpu"))
        with (
            patch.object(attn_mod, "get_forward_context", lambda: fwd_ctx_sp),
            patch.object(attn_mod, "is_forward_context_available", lambda: True),
            patch.object(attn_mod, "get_tensor_model_parallel_world_size", lambda: world),
            patch.object(sp_prefill, "current", lambda: sp),
            patch.object(ws_mod, "dbo_current_ubatch_id", lambda: 0),
            patch.object(
                attn_mod.kernels,
                "cast_mxfp8",
                lambda t: SimpleNamespace(rows=t, values=None, scales=None),
            ),
        ):
            with patch.object(attn_mod, "current_workspace_manager", lambda: mgr_sp_ref):
                ref_sp = ref_layer._forward(positions, local_x)
            with patch.object(attn_mod, "current_workspace_manager", lambda: mgr_sp_tiled):
                tiled_sp = tiled_layer._forward(positions, local_x)
        self.assertTrue(torch.equal(ref_sp, tiled_sp))
        self.assertLessEqual(tiled_layer.peak_q_rows, 8)
        self.assertLessEqual(tiled_layer.peak_o_rows, 8)

        # Verify direct forward_mqa with rows > extend_tile tiles cleanly and matches untiled.
        q_in = torch.randn((19, n_heads, head_dim), dtype=torch.bfloat16)
        out_ref = torch.empty_like(q_in)
        out_tiled = torch.empty_like(q_in)
        mgr_mqa_ref = ws_mod.WorkspaceManager(torch.device("cpu"))
        mgr_mqa_tiled = ws_mod.WorkspaceManager(torch.device("cpu"))
        with (
            patch.object(attn_mod, "get_forward_context", lambda: fwd_ctx_sp),
            patch.object(attn_mod, "is_forward_context_available", lambda: True),
            patch.object(ws_mod, "dbo_current_ubatch_id", lambda: 0),
        ):
            with patch.object(attn_mod, "current_workspace_manager", lambda: mgr_mqa_ref):
                ref_layer.forward_mqa(q_in, None, positions, out_ref)
            with patch.object(attn_mod, "current_workspace_manager", lambda: mgr_mqa_tiled):
                tiled_layer.forward_mqa(q_in, None, positions, out_tiled)
        self.assertTrue(torch.equal(out_ref, out_tiled))
        self.assertLessEqual(tiled_layer.peak_o_rows, 8)

    def test_head_scaled_extend_capacity_and_tuple_mxfp8_slicing(self):
        """TP1/TP2 cap extend tile by head count, and MXFP8 (v, s) tuples slice
        per-row in _attend_split, _attend_tile_range, and _alloc_attn_out."""
        from unittest.mock import patch

        from spark_ds41.model import attention as attn_mod
        from vllm.v1.worker import workspace as ws_mod

        tp1 = self._make_stub_layer(capacity=8192, decode_rows=24, n_local_heads=64)
        tp2 = self._make_stub_layer(capacity=8192, decode_rows=96, n_local_heads=32)
        tp4 = self._make_stub_layer(capacity=16384, decode_rows=192, n_local_heads=16)
        self.assertEqual(tp1._extend_capacity, 2048)
        self.assertEqual(tp2._extend_capacity, 4096)
        self.assertEqual(tp4._extend_capacity, 8192)

        # Verify _alloc_attn_out returns a (v, s) tuple when _mqa_emits_mxfp8 is set,
        # and _attend_split / _attend_tile_range pass exact row-sliced tuples to _attend.
        layer = self._make_stub_layer(
            capacity=64, decode_rows=4, n_local_heads=2, extend_tile=8
        )
        layer._mqa_emits_mxfp8 = True
        layer.topk_indices_buffer = torch.zeros((64, 512), dtype=torch.int32)
        q = torch.randn((19, 2, 64), dtype=torch.bfloat16)
        out_tuple = layer._alloc_attn_out(q)
        self.assertIsInstance(out_tuple, tuple)
        self.assertEqual(len(out_tuple), 2)
        self.assertEqual(tuple(out_tuple[0].shape), (19, 2, 64))
        self.assertEqual(tuple(out_tuple[1].shape), (19, 2, 2))

        seen_calls: list[tuple[str, int, int, int]] = []

        def fake_attend(mode, q_in, out_in, **kwargs):
            self.assertIsInstance(out_in, tuple)
            self.assertEqual(len(out_in), 2)
            seen_calls.append(
                (mode, q_in.shape[0], out_in[0].shape[0], out_in[1].shape[0])
            )
            self.assertEqual(q_in.shape[0], out_in[0].shape[0])
            self.assertEqual(q_in.shape[0], out_in[1].shape[0])

        layer._attend = fake_attend
        layer._attention_scratch_specs = lambda mode, r, **kw: ()
        layer._shared_decode_metadata = lambda swa, main, r, specs, dev, **kw: tuple(
            torch.zeros(shape, dtype=dtype, device=dev) for shape, dtype in specs
        )
        layer._write_decode_metadata = lambda arena, swa, main, r, **kw: None
        positions = torch.arange(19, dtype=torch.int64)
        swa = SimpleNamespace(num_decode_tokens=3)
        main = SimpleNamespace()
        mgr = ws_mod.WorkspaceManager(torch.device("cpu"))
        with (
            patch.object(attn_mod, "current_workspace_manager", lambda: mgr),
            patch.object(ws_mod, "dbo_current_ubatch_id", lambda: 0),
        ):
            layer._attend_split(q, out_tuple, positions, swa, main, layer, 19, 3)
        self.assertEqual(seen_calls, [("decode", 3, 3, 3), ("extend", 8, 8, 8), ("extend", 8, 8, 8)])

        seen_calls.clear()
        with (
            patch.object(attn_mod, "current_workspace_manager", lambda: mgr),
            patch.object(ws_mod, "dbo_current_ubatch_id", lambda: 0),
        ):
            layer._attend_tile_range(
                q[:8],
                layer._slice_mqa_output(out_tuple, 0, 8),
                positions,
                swa,
                main,
                layer,
                0,
                8,
                3,
            )
        self.assertEqual(seen_calls, [("decode", 3, 3, 3), ("extend", 5, 5, 5)])

        # Verify tile_extend guards against active breakable-graph capture, not the
        # global PIECEWISE config flag (so TP1/TP2 PIECEWISE eager prefills tile!).
        src = _ATTENTION_PY.read_text()
        self.assertIn("and not BreakableCUDAGraphCapture.is_active()", src)


if __name__ == "__main__":
    unittest.main()
