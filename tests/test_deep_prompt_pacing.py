"""A very deep prompt and the streams beside it take turns (no GPU, no installed vLLM).

The real ``SparkSchedulerMixin`` runs in a step loop that follows vLLM patches 0008, 0037
and 0051 for one long running prompt beside running decodes, with nothing waiting. The
same case on vLLM's own scheduler is ``packages/spark_ds41/tests/v1/core/test_deep_prompt_pacing.py``.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from tests.test_prefill_segment_starvation import (  # noqa: E402
    _install_request_status_for_call,
    _load_mixin_module,
    _req_status_enum,
    _restore_modules,
)

CHUNK = 18432
MIN_TOKENS = 4096
MILLION = 1_000_000


class _Request(SimpleNamespace):
    __hash__ = object.__hash__


def _prompt(computed: int, tokens: int = MILLION) -> _Request:
    return _Request(
        request_id="deep",
        num_tokens=tokens,
        num_prompt_tokens=tokens,
        num_computed_tokens=computed,
        num_output_tokens=0,
        num_output_placeholders=0,
        is_prefill_chunk=True,
        sampling_params=None,
    )


def _stream(name: str) -> _Request:
    return _Request(
        request_id=name,
        num_tokens=101,
        num_prompt_tokens=50,
        num_computed_tokens=100,
        num_output_tokens=51,
        num_output_placeholders=0,
        is_prefill_chunk=False,
        sampling_params=None,
    )


def _scheduler(mixin, deep, streams: int, *, chunk: int = CHUNK, pipeline: int = 1):
    class Scheduler(mixin):
        def _needs_no_more_steps(self, req) -> bool:
            return False

        def _ec_transfer_pending(self, req, computed) -> bool:
            return False

        def _prefill_segment_layer_info(self):
            return 40, None

        def _spark_waiting_computed_tokens(self, req) -> int:
            return req.num_computed_tokens

    s = Scheduler()
    s.scheduler_config = SimpleNamespace(
        long_prefill_token_threshold=chunk, max_num_batched_tokens=chunk,
        align_prefill_chunks=True, async_scheduling=True,
    )
    s.parallel_config = SimpleNamespace(pipeline_parallel_size=pipeline)
    s.vllm_config = SimpleNamespace(additional_config={})  # every expert in memory
    s._prefill_segments_cfg = SimpleNamespace(
        enabled=pipeline == 1,
        min_tokens=MIN_TOKENS,
        boundaries=(2, 5, 8, 11, 14, 17, 20),
        max_interleave_steps=1,
    )
    s.running = [*(_stream(f"s{i}") for i in range(streams)), deep]
    s.requests = {r.request_id: r for r in s.running}
    s.waiting, s.skipped_waiting, s.kv_holding_waiting = [], [], []
    s.max_num_running_reqs = s.max_num_active_reqs = 32
    s.num_waiting_for_streaming_input = 0
    s.current_step = 0
    s.is_encoder_decoder = s.is_mm_encoder_only = False
    s.prefill_yield, s.prefill_yield_limit_s = True, 10.0
    s.sink_rejection = False
    s._pause_state = SimpleNamespace(name="UNPAUSED")
    s._prefill_yield_since, s._first_decode_due, s._inflight_prefills = {}, set(), set()
    s._last_prefill_step_at = s._last_prefill_output_id = None
    s._last_prefill_step_est_s = s._prefill_stall_accum_s = 0.0
    s._prefill_decode_interleave_remaining = 0
    s._paused_prefill, s._prefill_segment_defer_steps = None, 0
    return s


def _step(s, deep) -> tuple[bool, int]:
    """One scheduler step: whether the streams ran, and the size of a chunk begun."""
    s.current_step += 1
    mode = s._spark_begin_prefill_segment_step(CHUNK + 192)
    paused = s._paused_prefill
    if mode == "resume":
        _, last = s._spark_next_prefill_segment(paused, deep)
        paused.interleaved_steps = 0
        if last:
            s._paused_prefill = None
            _ran(s, {deep.request_id: paused.chunk_tokens})
        else:
            paused.next_segment_idx += 1
        return False, 0

    _, decode_due, _, yield_long, decodes = s._spark_begin_step_yield(0, 0)
    force = s._spark_should_force_start_prefill_segment(mode)
    scheduled: dict[str, int] = {}
    deferred = started = False
    begun = 0
    for req in s.running:
        if req is not deep:
            if not force:
                scheduled[req.request_id] = 1
            continue
        if paused is not None:
            continue
        done = deep.num_computed_tokens
        if yield_long and not force and (
            decode_due or not s._prefill_finishes_in_chunk(done, deep.num_tokens, decodes)
        ):
            continue
        tokens = s._aligned_prefill_chunk(done, deep.num_tokens - done, decodes)
        action, encoder_only, segments = s._spark_plan_prefill_segment(
            deep,
            done,
            tokens,
            is_prefill=True,
            has_other_scheduled=bool(scheduled),
            num_runnable_decodes=decodes,
            force_start=force,
            seg_mode=mode,
        )
        if action == "defer":
            deferred = True
        elif action == "start":
            s._spark_start_paused_prefill(deep, done, tokens, encoder_only, segments)
            started, begun = True, tokens
        else:
            scheduled[deep.request_id] = begun = tokens
    if mode == "interleave":
        paused.interleaved_steps += 1
    elif not started:
        # Patch 0051's end-of-step rule.
        if scheduled.get(deep.request_id, 0) >= MIN_TOKENS:
            s._prefill_segment_defer_steps = 0
        elif deferred and scheduled:
            s._prefill_segment_defer_steps += 1
        elif not s._spark_has_any_long_prefill():
            s._prefill_segment_defer_steps = 0
        elif scheduled and len(s.running) < s.max_num_active_reqs:
            s._prefill_segment_defer_steps += 1
    if scheduled:
        _ran(s, scheduled)
    return any(name != deep.request_id for name in scheduled), begun


def _ran(s, scheduled: dict[str, int]) -> None:
    for name, tokens in scheduled.items():
        req = s.requests[name]
        req.num_computed_tokens += tokens
        if name == "deep":
            req.is_prefill_chunk = req.num_computed_tokens < req.num_tokens
        else:
            req.num_tokens += tokens
    s._spark_after_schedule(SimpleNamespace(num_scheduled_tokens=scheduled))


def _run(s, deep, stop: int) -> tuple[int, Counter]:
    """Prefill to ``stop``: the most steps in a row without the streams, and the chunks."""
    worst = waited = 0
    chunks: Counter = Counter()
    for _ in range(20_000):
        if deep.num_computed_tokens >= stop:
            return worst, chunks
        streams_ran, begun = _step(s, deep)
        waited = 0 if streams_ran else waited + 1
        worst = max(worst, waited)
        if begun:
            chunks[begun] += 1
    raise AssertionError("the deep prompt stopped moving")


class DeepPromptPacingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mixin = _load_mixin_module().SparkSchedulerMixin
        cls.status = _req_status_enum()

    def setUp(self) -> None:
        self._saved = _install_request_status_for_call(self.status)
        self.addCleanup(lambda: _restore_modules(self._saved))

    def test_streams_run_between_a_deep_prompts_pieces(self) -> None:
        for start in (0, 200_000, 276_480, 600_000):
            for streams in (1, 8, 31):
                with self.subTest(start=start, streams=streams):
                    deep = _prompt(start)
                    s = _scheduler(self.mixin, deep, streams)
                    worst, _ = _run(s, deep, start + 150_000)
                    self.assertLessEqual(worst, 1)

    def test_a_chunk_that_can_pause_keeps_its_size_at_every_depth(self) -> None:
        for start in (0, 276_480, 28 * CHUNK, 40 * CHUNK):
            with self.subTest(start=start):
                deep = _prompt(start)
                _, chunks = _run(_scheduler(self.mixin, deep, 8), deep, start + 5 * CHUNK)
                self.assertEqual(chunks, {CHUNK: 5})

    def test_pipeline_shapes_have_no_pauses_and_keep_the_smaller_deep_chunks(self) -> None:
        for start, size in ((0, CHUNK), (294_912, 4096), (589_824, 2048)):
            with self.subTest(start=start):
                s = _scheduler(self.mixin, _prompt(start), 8, pipeline=2)
                self.assertEqual(s._aligned_prefill_chunk(start, 400_000, 8), size)
                self.assertEqual(s._aligned_prefill_chunk(start, 400_000, 0), CHUNK)

    def test_both_chunk_rules_agree(self) -> None:
        for pipeline in (1, 2):
            for start in (0, 262_143, 262_144, 524_287, 524_288):
                for decodes in (0, 8):
                    deep = _prompt(start)
                    s = _scheduler(self.mixin, deep, 8, pipeline=pipeline)
                    self.assertEqual(
                        s._context_aware_chunk_threshold(start, decodes),
                        s._spark_context_aware_chunk_threshold(deep, CHUNK, decodes),
                    )

    def test_the_threshold_vllm_passes_in_is_kept(self) -> None:
        # vLLM passes 0 (no limit) for a prompt that is alone, or a raised threshold.
        for pipeline, raised in ((1, 30_000), (2, 4096)):
            deep = _prompt(300_000)
            s = _scheduler(self.mixin, deep, 8, pipeline=pipeline)
            self.assertEqual(s._spark_context_aware_chunk_threshold(deep, 0, 0), 0)
            self.assertEqual(
                s._spark_context_aware_chunk_threshold(deep, 30_000, 8), raised
            )

    def test_a_small_chunk_of_a_long_prompt_ends_its_turn(self) -> None:
        # A chunk below the segment length runs whole. It must still hand the next step
        # over, or the prompt takes every step until it ends.
        deep = _prompt(600_000)
        s = _scheduler(self.mixin, deep, 8, chunk=2048)
        worst, chunks = _run(s, deep, 700_000)
        self.assertEqual(set(chunks) - {2048}, {2048 - 600_000 % 2048})
        self.assertLessEqual(worst, 1)

    def test_a_streams_step_does_not_end_the_long_prompts_wait(self) -> None:
        for min_tokens in (1, MIN_TOKENS):
            with self.subTest(min_tokens=min_tokens):
                s = _scheduler(self.mixin, _prompt(600_000), 8)
                s._prefill_segments_cfg.min_tokens = min_tokens
                s._prefill_segment_defer_steps = 3
                _ran(s, {"s0": 1, "s1": 1})
                self.assertEqual(s._prefill_segment_defer_steps, 3)


if __name__ == "__main__":
    unittest.main()
