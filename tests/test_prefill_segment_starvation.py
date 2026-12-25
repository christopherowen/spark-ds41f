"""Offline CPU unit tests for prefill layer-segment starvation fixes (S1-S6).

Tests the real ``packages/spark_ds41/spark_ds41/scheduler/mixin.py`` without
requiring a GPU or an installed ``vllm`` package, and validates the staged
vLLM integration patch under ``experiments/2026-12-23-prefill-segment-starvation/``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any
import unittest

ROOT = Path(__file__).resolve().parents[1]
MIXIN_PATH = ROOT / "packages" / "spark_ds41" / "spark_ds41" / "scheduler" / "mixin.py"
DRAFT_DEPTH_PATH = MIXIN_PATH.with_name("draft_depth.py")
PATCH_PATH = (
    ROOT
    / "experiments"
    / "2026-12-23-prefill-segment-starvation"
    / "0045-Prevent-prefill-layer-segment-starvation.patch"
)


def _load_mixin_module() -> Any:
    """Load real SparkSchedulerMixin with minimal stubs if vllm is absent."""
    created: dict[str, types.ModuleType | None] = {}

    def _ensure_stub(name: str, attrs: dict[str, Any] | None = None) -> types.ModuleType:
        if name in sys.modules:
            mod = sys.modules[name]
            if attrs:
                for key, val in attrs.items():
                    if not hasattr(mod, key):
                        setattr(mod, key, val)
            return mod
        created[name] = None
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        if attrs:
            for key, val in attrs.items():
                setattr(mod, key, val)
        sys.modules[name] = mod
        return mod

    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            _ensure_stub("numpy")

    try:
        from vllm.v1.request import RequestStatus  # noqa: F401
    except ImportError:
        class RequestStatus(Enum):
            WAITING = auto()
            PREEMPTED = auto()
            RUNNING = auto()

        _ensure_stub("vllm")
        _ensure_stub("vllm.v1")
        _ensure_stub("vllm.v1.request", {"RequestStatus": RequestStatus})

    try:
        import spark_ds41.scheduler.draft_depth  # noqa: F401
    except ImportError:
        # The mixin's one import from its own package, itself plain Python.
        _ensure_stub("spark_ds41")
        _ensure_stub("spark_ds41.scheduler")
        name = "spark_ds41.scheduler.draft_depth"
        depth_spec = importlib.util.spec_from_file_location(name, DRAFT_DEPTH_PATH)
        assert depth_spec is not None and depth_spec.loader is not None
        depth = importlib.util.module_from_spec(depth_spec)
        created[name] = None
        sys.modules[name] = depth
        depth_spec.loader.exec_module(depth)

    spec = importlib.util.spec_from_file_location("_spark_mixin_under_test", MIXIN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_spark_mixin_under_test"] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("_spark_mixin_under_test", None)
        for name in created:
            sys.modules.pop(name, None)


def _req_status_enum() -> Any:
    try:
        from vllm.v1.request import RequestStatus

        return RequestStatus
    except ImportError:

        class RequestStatus(Enum):
            WAITING = auto()
            PREEMPTED = auto()
            RUNNING = auto()

        return RequestStatus


@dataclass(frozen=True, slots=True)
class _SegCfg:
    enabled: bool = True
    min_tokens: int = 4096
    boundaries: tuple[int, ...] = (2, 8, 14, 20)
    max_interleave_steps: int = 4


@dataclass
class _FakeReq:
    request_id: str
    num_tokens: int
    status: Any
    num_computed_tokens: int = 0
    is_prefill_chunk: bool = False
    next_decode_eligible_step: int = 0
    num_output_placeholders: int = 0
    num_stale_output_tokens: int = 0
    drop_stale_output: bool = False


class _CountingKVCacheManager:
    def __init__(self, computed_map: dict[str, int] | None = None) -> None:
        self.boundary_checkpoints = None
        self.computed_map = computed_map or {}
        self.lookup_calls: list[str] = []

    def get_computed_blocks(self, req: _FakeReq) -> tuple[Any, int]:
        self.lookup_calls.append(req.request_id)
        return (None, self.computed_map.get(req.request_id, 0))


def _make_harness(
    mixin_mod: Any,
    *,
    enabled: bool = True,
    min_tokens: int = 4096,
    max_interleave_steps: int = 4,
    max_num_running_reqs: int = 32,
) -> Any:
    status_enum = _req_status_enum()

    class _Harness(mixin_mod.SparkSchedulerMixin):
        def __init__(self) -> None:
            self.running: list[_FakeReq] = []
            self.waiting: deque[_FakeReq] = deque()
            self.skipped_waiting: deque[_FakeReq] = deque()
            self.kv_holding_waiting: deque[_FakeReq] = deque()
            self.requests: dict[str, _FakeReq] = {}
            self.connector = None
            self.kv_cache_manager = _CountingKVCacheManager()
            self._pause_state = types.SimpleNamespace(name="UNPAUSED")
            self.max_num_running_reqs = max_num_running_reqs
            self.max_num_active_reqs = max_num_running_reqs
            self.num_waiting_for_streaming_input = 0
            self.current_step = 0
            self.is_encoder_decoder = False
            self.is_mm_encoder_only = False
            self.parallel_config = types.SimpleNamespace(pipeline_parallel_size=1)
            self._prefill_segments_cfg = _SegCfg(
                enabled=enabled,
                min_tokens=min_tokens,
                max_interleave_steps=max_interleave_steps,
            )
            self._paused_prefill = None
            self._prefill_segment_defer_steps = 0
            self._status_enum = status_enum

        def _needs_no_more_steps(self, req: _FakeReq) -> bool:
            return False

        def _ec_transfer_pending(self, req: _FakeReq, computed: int) -> bool:
            return False

    return _Harness()


def _install_request_status_for_call(status_enum: Any) -> dict[str, types.ModuleType | None]:
    saved: dict[str, types.ModuleType | None] = {}
    if "vllm.v1.request" in sys.modules:
        return saved
    for name in ("vllm", "vllm.v1", "vllm.v1.request"):
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = mod
    sys.modules["vllm.v1.request"].RequestStatus = status_enum  # type: ignore[attr-defined]
    return saved


def _restore_modules(saved: dict[str, types.ModuleType | None]) -> None:
    for name, prev in saved.items():
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev


class PrefillSegmentStarvationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mixin_mod = _load_mixin_module()
        cls.RequestStatus = _req_status_enum()

    def setUp(self) -> None:
        self._saved_mods = _install_request_status_for_call(self.RequestStatus)

    def tearDown(self) -> None:
        _restore_modules(self._saved_mods)

    def test_s1_bounded_force_start_under_waiting_shorts(self) -> None:
        """Short waiting requests defer long prefills up to a bounded cap, not indefinitely."""
        h = _make_harness(self.mixin_mod, max_interleave_steps=4, min_tokens=4096)
        h.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h.waiting.append(_FakeReq("long-0", 8192, self.RequestStatus.WAITING))

        # max(4 * 2, 4 + 4) == 8
        for steps in (0, 4, 7):
            h._prefill_segment_defer_steps = steps
            self.assertFalse(
                h._spark_should_force_start_prefill_segment("normal"),
                f"expected short priority to hold at defer_steps={steps}",
            )

        h._prefill_segment_defer_steps = 8
        self.assertTrue(
            h._spark_should_force_start_prefill_segment("normal"),
            "expected force_start to trigger once bounded short-defer cap is reached",
        )

    def test_s1_small_max_interleave_uses_plus_four_floor(self) -> None:
        """When max_interleave * 2 < max_interleave + 4, the cap is max_interleave + 4."""
        h = _make_harness(self.mixin_mod, max_interleave_steps=2, min_tokens=4096)
        h.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h.waiting.append(_FakeReq("long-0", 8192, self.RequestStatus.WAITING))

        h._prefill_segment_defer_steps = 5
        self.assertFalse(h._spark_should_force_start_prefill_segment("normal"))
        h._prefill_segment_defer_steps = 6
        self.assertTrue(h._spark_should_force_start_prefill_segment("normal"))

    def test_s2_defer_short_helper_during_force_start(self) -> None:
        """When forcing a long prefill, short requests (< min_tokens) are deferred."""
        h = _make_harness(self.mixin_mod, min_tokens=4096)
        h.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h.waiting.append(_FakeReq("long-0", 8192, self.RequestStatus.WAITING))

        self.assertTrue(h._spark_should_defer_short_for_force_start(512))
        self.assertTrue(h._spark_should_defer_short_for_force_start(4095))
        self.assertFalse(h._spark_should_defer_short_for_force_start(4096))
        self.assertFalse(h._spark_should_defer_short_for_force_start(8192))

        # Disabled config never defers short requests.
        h._prefill_segments_cfg = _SegCfg(enabled=False, min_tokens=4096)
        self.assertFalse(h._spark_should_defer_short_for_force_start(512))

    def test_s3_has_any_long_prefill_ignores_slot_saturation(self) -> None:
        """Long prefill detection used for defer-counter preservation ignores max_active."""
        h = _make_harness(self.mixin_mod, min_tokens=4096, max_num_running_reqs=2)
        h.running.extend(
            [
                _FakeReq("d-0", 512, self.RequestStatus.RUNNING, num_computed_tokens=511),
                _FakeReq("d-1", 512, self.RequestStatus.RUNNING, num_computed_tokens=511),
            ]
        )
        h.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h.waiting.append(_FakeReq("long-0", 8192, self.RequestStatus.WAITING))

        self.assertFalse(h._spark_has_long_prefill_candidate())
        self.assertTrue(h._spark_has_any_long_prefill())
        # Short request (< min_tokens) must be skipped before KV prefix lookup.
        self.assertNotIn("short-0", h.kv_cache_manager.lookup_calls)

    def test_s4_waiting_scan_depth_and_short_prompt_skip(self) -> None:
        """Long candidate behind 20 short waiting requests is detected without probing shorts."""
        h = _make_harness(self.mixin_mod, min_tokens=4096)
        for i in range(20):
            h.waiting.append(_FakeReq(f"short-{i}", 512, self.RequestStatus.WAITING))
        h.waiting.append(_FakeReq("long-20", 8192, self.RequestStatus.WAITING))

        self.assertTrue(h._spark_has_long_prefill_candidate())
        self.assertEqual(h.kv_cache_manager.lookup_calls, ["long-20"])

        # Long request at position 64 (0-indexed) is beyond scan depth 64.
        h_deep = _make_harness(self.mixin_mod, min_tokens=4096)
        for i in range(64):
            h_deep.waiting.append(_FakeReq(f"short-{i}", 512, self.RequestStatus.WAITING))
        h_deep.waiting.append(_FakeReq("long-64", 8192, self.RequestStatus.WAITING))
        self.assertFalse(h_deep._spark_has_long_prefill_candidate())
        self.assertEqual(h_deep.kv_cache_manager.lookup_calls, [])

    def test_s5_paused_interleave_advances_to_resume(self) -> None:
        """Paused prefill gets at most one grace step at max_interleave, then resumes."""
        h = _make_harness(self.mixin_mod, max_interleave_steps=4, min_tokens=4096)
        long_req = _FakeReq("long-0", 8192, self.RequestStatus.RUNNING, is_prefill_chunk=True)
        h.requests["long-0"] = long_req
        h.running.append(long_req)
        h.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h._paused_prefill = self.mixin_mod._PausedPrefill(
            req_id="long-0",
            chunk_tokens=8192,
            num_computed_at_start=0,
            is_encoder_only=False,
            segments=((0, 2), (2, 8), (8, 61)),
            next_segment_idx=1,
            interleaved_steps=4,
        )

        self.assertEqual(h._spark_begin_prefill_segment_step(16384), "interleave")
        h._paused_prefill.interleaved_steps = 5
        self.assertEqual(h._spark_begin_prefill_segment_step(16384), "resume")

    def test_s6_non_regression_boundaries(self) -> None:
        """Decode-only triggers at max_interleave, short-only never forces, max_interleave=0 forces at 0."""
        # Decode-only + long -> forces at max_interleave == 4.
        h = _make_harness(self.mixin_mod, max_interleave_steps=4, min_tokens=4096)
        h.running.append(_FakeReq("d-0", 512, self.RequestStatus.RUNNING, num_computed_tokens=511))
        h.waiting.append(_FakeReq("long-0", 8192, self.RequestStatus.WAITING))
        h._prefill_segment_defer_steps = 3
        self.assertFalse(h._spark_should_force_start_prefill_segment("normal"))
        h._prefill_segment_defer_steps = 4
        self.assertTrue(h._spark_should_force_start_prefill_segment("normal"))

        # Short-only -> never forces even with large defer count.
        h_short = _make_harness(self.mixin_mod, max_interleave_steps=4, min_tokens=4096)
        h_short.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h_short._prefill_segment_defer_steps = 100
        self.assertFalse(h_short._spark_should_force_start_prefill_segment("normal"))

        # max_interleave == 0 with waiting short -> cap is 0, forces immediately.
        h_zero = _make_harness(self.mixin_mod, max_interleave_steps=0, min_tokens=4096)
        h_zero.waiting.append(_FakeReq("short-0", 512, self.RequestStatus.WAITING))
        h_zero.waiting.append(_FakeReq("long-0", 8192, self.RequestStatus.WAITING))
        h_zero._prefill_segment_defer_steps = 0
        self.assertTrue(h_zero._spark_should_force_start_prefill_segment("normal"))

    def test_vllm_patch_is_well_formed_and_scoped(self) -> None:
        """Staged vLLM patch 0045 parses cleanly and modifies only scheduler.py."""
        self.assertTrue(PATCH_PATH.is_file(), f"missing patch: {PATCH_PATH}")
        text = PATCH_PATH.read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^From: .+ <.+>$")
        self.assertIn("Subject: [PATCH] Prevent prefill layer-segment starvation", text)

        diff_files = [
            line[len("diff --git ") :]
            for line in text.splitlines()
            if line.startswith("diff --git ")
        ]
        self.assertEqual(
            diff_files,
            ["a/vllm/v1/core/sched/scheduler.py b/vllm/v1/core/sched/scheduler.py"],
        )

        # Verify all expected scheduler guards are present.
        for snippet in (
            "_spark_seg_force_fallback = False",
            "self._spark_should_defer_short_for_force_start(",
            "self.encoder_cache_manager.free(request)",
            "_ran_unsegmented_long",
            "if self._spark_has_any_long_prefill():",
            "self._paused_prefill.interleaved_steps += 1",
            "and num_active_now < self.max_num_active_reqs",
        ):
            self.assertIn(snippet, text, f"missing expected guard in 0045 patch: {snippet}")

    def test_vllm_patch_excludes_decode_from_unsegmented_long_reset(self) -> None:
        """_ran_unsegmented_long must check prefill work, not raw decode token counts."""
        added = "\n".join(
            line[1:]
            for line in PATCH_PATH.read_text(encoding="utf-8").splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        self.assertIn("req.is_prefill_chunk", added)
        self.assertIn("for req in scheduled_running_reqs", added)
        self.assertIn("req.request_id not in scheduled_spec_decode_tokens", added)
        self.assertIn("num_scheduled_tokens.get(req.request_id, 0) > 1", added)
        self.assertIn("for req in scheduled_new_reqs", added)
        self.assertNotIn("for toks in num_scheduled_tokens.values()", added)

    def test_vllm_patch_classifies_waiting_force_start_with_uncapped_remainder(self) -> None:
        """Waiting force_start guard must pass uncapped uncached remainder, not chunked num_new_tokens."""
        added_lines = [
            line[1:]
            for line in PATCH_PATH.read_text(encoding="utf-8").splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        added = "\n".join(added_lines)
        self.assertIn(
            "self._spark_should_defer_short_for_force_start(\n"
            "                        request.num_tokens - num_computed_tokens\n"
            "                    )",
            added,
        )
        self.assertNotIn(
            "self._spark_should_defer_short_for_force_start(\n"
            "                        num_new_tokens\n"
            "                    )",
            added,
        )


if __name__ == "__main__":
    unittest.main()
