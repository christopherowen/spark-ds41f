"""Replays the engine's step order with the real scheduler methods of one mixin.py.

    python3 replay.py <mixin.py>        # in the image, or anywhere vllm.v1.request imports

``schedule`` follows the running loop, the waiting loop and the layer-segment rules of the
vLLM patches 0008 and 0037. Time is assumed: 15,200 prefill tok/s and 30 ms a decode step.
"""

import importlib.util
import sys
from collections import deque
from types import SimpleNamespace

from vllm.v1.request import RequestStatus

CHUNK, BUDGET = 18_432, 18_432 + 192
PREFILL_TOKENS_PER_S, DECODE_STEP_S = 15_200.0, 0.030
LAYERS, ENCODER_LAYERS = 43, 20
CUTS = (0, 2, 5, 8, 11, 14, 17, 20, LAYERS)
now = [0.0]


def load(path):
    name = "spark_ds41.scheduler.replayed_mixin"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.time = SimpleNamespace(monotonic=lambda: now[0])
    return module.SparkSchedulerMixin


class Queue(deque):
    def remove_requests(self, requests):
        gone = {id(r) for r in requests}
        kept = [r for r in self if id(r) not in gone]
        self.clear()
        self.extend(kept)

    prepend_request = deque.appendleft


class Request(SimpleNamespace):
    __hash__ = object.__hash__


def request(name, tokens, arrival, computed=0):
    return Request(
        request_id=name, num_tokens=tokens, num_prompt_tokens=tokens,
        num_computed_tokens=computed, arrival_time=arrival, status=RequestStatus.WAITING,
        is_prefill_chunk=False, num_output_tokens=0, num_stale_output_tokens=0,
        num_output_placeholders=0, first_token=None,
    )


def scheduler(mixin):
    class Scheduler(mixin):
        def _needs_no_more_steps(self, r):
            return False

        def _ec_transfer_pending(self, r, n):
            return False

        def _prefill_segment_layer_info(self):
            return LAYERS, ENCODER_LAYERS

        def _compute_prefill_segments(self, r, start, tokens):
            return False, tuple(zip(CUTS, CUTS[1:]))

    s = Scheduler.__new__(Scheduler)
    s.__dict__.update(
        running=[], waiting=Queue(), requests={}, policy=SimpleNamespace(value="fcfs"),
        cache_aware_window=0, current_step=0, max_num_running_reqs=32,
        num_waiting_for_streaming_input=0, prefill_yield=True, prefill_yield_limit_s=10.0,
        max_parallel_prefills=1, _prefill_yield_since={}, _first_decode_due=set(),
        _last_prefill_step_at=None, _last_prefill_step_est_s=0.0, _last_prefill_output_id=None,
        _prefill_stall_accum_s=0.0, _prefill_decode_interleave_remaining=0,
        _paused_prefill=None, _prefill_segment_defer_steps=0, _inflight_prefills=set(),
        sink_rejection=False, _pause_state=SimpleNamespace(name="UNPAUSED"),
        _prefill_segments_cfg=SimpleNamespace(
            enabled=True, min_tokens=4096, boundaries=CUTS[1:-1], max_interleave_steps=1),
        scheduler_config=SimpleNamespace(
            long_prefill_token_threshold=CHUNK, align_prefill_chunks=True, async_scheduling=True),
        kv_cache_manager=SimpleNamespace(get_num_cached_tokens=lambda r: 0),
    )
    return s


def resume(s):
    """The next layer segment of the paused prefill: (tokens by request, share of a chunk)."""
    paused = s._paused_prefill
    first, last = paused.segments[paused.next_segment_idx]
    paused.interleaved_steps = 0
    paused.next_segment_idx += 1
    if paused.next_segment_idx == len(paused.segments):
        s._paused_prefill = None
        r = s.requests[paused.req_id]
        r.num_computed_tokens += paused.chunk_tokens
        r.is_prefill_chunk = r.num_computed_tokens < r.num_tokens
        if not r.is_prefill_chunk:
            s._inflight_prefills.discard(r)
        s._spark_after_schedule(
            SimpleNamespace(num_scheduled_tokens={r.request_id: paused.chunk_tokens}))
    # The layers past the encoder run only the prompt's last tokens.
    share = (last - first) / ENCODER_LAYERS if last <= ENCODER_LAYERS else 0.02
    return {paused.req_id: paused.chunk_tokens}, share


def schedule(s):
    s.current_step += 1
    mode = s._spark_begin_prefill_segment_step(BUDGET)
    if mode == "resume":
        return resume(s)
    paused = s._paused_prefill.req_id if s._paused_prefill else None
    force = s._spark_should_force_start_prefill_segment(mode)
    at, interleave_due, short, yield_long, decodes = s._spark_begin_step_yield(CHUNK, BUDGET)
    out, held, budget, share = {}, [], BUDGET, 1.0
    started = deferred = admitted = False

    def place(r, tokens):
        """Plan and take one prefill step: whether the request got it."""
        nonlocal budget, started, deferred, share
        action, encoder_only, segments = s._spark_plan_prefill_segment(
            r, r.num_computed_tokens, tokens, is_prefill=tokens > 1,
            has_other_scheduled=bool(out), num_runnable_decodes=decodes,
            force_start=force, seg_mode=mode)
        if action == "defer":
            deferred = True
            return False
        if action == "start":
            s._spark_start_paused_prefill(
                r, r.num_computed_tokens, tokens, encoder_only, segments)
            started, share = True, CUTS[1] / ENCODER_LAYERS
        out[r.request_id] = tokens
        budget -= tokens
        return True

    def run_running():
        nonlocal budget
        for r in list(s.running):
            if budget <= 0 or started:
                break
            if r.request_id in out or r.request_id == paused:
                continue
            if force and not r.is_prefill_chunk:
                continue
            if (
                yield_long and not force and r.is_prefill_chunk and r not in held
                and (interleave_due or not (
                    s._prefill_finishes_in_chunk(r.num_computed_tokens, r.num_tokens, decodes)
                    or s._prefill_yield_expired(r.request_id, at)))
            ):
                held.append(r)
                if not interleave_due:
                    s._prefill_yield_since.setdefault(r.request_id, at)
                continue
            if not r.is_prefill_chunk:
                out[r.request_id] = 1
                budget -= 6
                continue
            tokens = s._aligned_prefill_chunk(
                r.num_computed_tokens, r.num_tokens - r.num_computed_tokens, decodes)
            if tokens <= budget:
                place(r, tokens)

    run_running()
    for r in [] if started else list(s.waiting):
        if budget <= 0 or started or len(s.running) >= s.max_num_running_reqs:
            break
        is_short = s._prefill_finishes_in_chunk(r.num_computed_tokens, r.num_tokens, decodes)
        if interleave_due and not force and not (is_short and short):
            continue
        if not is_short and len(s._inflight_prefills) >= s.max_parallel_prefills:
            continue
        if yield_long and not force and not is_short:
            if interleave_due or not s._prefill_yield_expired(r.request_id, at):
                if not interleave_due:
                    s._prefill_yield_since.setdefault(r.request_id, at)
                continue
        tokens = s._aligned_prefill_chunk(r.num_computed_tokens, r.num_tokens, decodes)
        if tokens > budget:
            break
        if not place(r, tokens):
            continue
        s.waiting.remove(r)
        s.running.append(r)
        r.status = RequestStatus.RUNNING
        admitted = admitted or yield_long
        if not started:
            r.is_prefill_chunk = tokens < r.num_tokens
            if r.is_prefill_chunk:
                s._inflight_prefills.add(r)
    if force and not started and not out:
        s._prefill_segment_defer_steps = 0
        force = False
        run_running()
    if held and not (started or interleave_due or admitted) and mode != "interleave":
        yield_long = False
        run_running()
    if mode == "interleave":
        if not out:
            return resume(s)
        s._paused_prefill.interleaved_steps += 1
    elif mode == "normal" and not started:
        if not deferred:
            s._prefill_segment_defer_steps = 0
        elif out:
            s._prefill_segment_defer_steps += 1
    if not started:
        for name, tokens in out.items():
            r = s.requests[name]
            if r.num_computed_tokens >= r.num_tokens:
                r.num_tokens += 1
            r.num_computed_tokens += tokens
            r.is_prefill_chunk = r.num_computed_tokens < r.num_tokens
            if not r.is_prefill_chunk:
                s._inflight_prefills.discard(r)
        s._spark_after_schedule(SimpleNamespace(num_scheduled_tokens=out))
    return out, share


def replay(mixin, streams, arrivals):
    """(seconds from arrival to first token by prompt, longest time no stream decoded)."""
    now[0] = 0.0
    s, prompts, todo = scheduler(mixin), [], sorted(arrivals, key=lambda a: a[2])
    for i in range(streams):
        r = request(f"stream{i}", 50, 0.0, computed=50)
        r.status = RequestStatus.RUNNING
        s.running.append(r)
        s.requests[r.request_id] = r
    gap = longest = 0.0
    while todo or any(r.first_token is None for r in prompts):
        while todo and todo[0][2] <= now[0]:
            r = request(*todo.pop(0))
            prompts.append(r)
            s.requests[r.request_id] = r
            s.waiting.append(r)
        out, share = schedule(s)
        decoded = any(tokens == 1 for tokens in out.values())
        step = sum(n for n in out.values() if n > 1) / PREFILL_TOKENS_PER_S * share
        step += DECODE_STEP_S if decoded else 0.0
        now[0] += step or 0.001
        gap = 0.0 if decoded else gap + step
        longest = max(longest, gap)
        for r in prompts:
            if r.first_token is None and r.num_computed_tokens >= r.num_prompt_tokens:
                r.first_token = now[0]
                s.running.remove(r)
    return {r.request_id: r.first_token - r.arrival_time for r in prompts}, longest


def main():
    mixin = load(sys.argv[1])
    million = ("long", 1_000_000, 0.0)
    cases = {
        "10K": [("p", 10_000, 5.0)],
        "40K": [("p", 40_000, 5.0)],
        "200K": [("p", 200_000, 5.0)],
        "ten of 40K": [(f"p{i}", 40_000, 5.0 + 6 * i) for i in range(10)],
    }
    for streams in (0, 8):
        for name, prompts in cases.items():
            first, longest = replay(mixin, streams, [million, *prompts])
            long = first.pop("long")
            mean = sum(first.values()) / len(first)
            stopped = f", streams stopped {longest:.2f} s at most" if streams else ""
            print(f"{streams} streams, {name}: first token {mean:.1f} s, "
                  f"long prompt {long:.1f} s{stopped}")


if __name__ == "__main__":
    main()
