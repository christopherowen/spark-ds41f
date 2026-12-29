"""Buffers whose rows past the first ``BODY_ROWS`` have memory only during long prompts."""

import ctypes
import os
import time

import pytest
import torch

from spark_ds41 import cluster_features, prompt_memory
from spark_ds41.expert_slots import cache
from spark_ds41.prompt_memory import BODY_ROWS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(prompt_memory, "enabled", lambda: True)
    monkeypatch.setattr(prompt_memory, "_buffers", [])
    # Not those of an engine that an earlier test configured.
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", cluster_features.ChunkSizes)


def free() -> int:
    """Free memory with what Linux holds back for its CPUs: with 64 KiB pages that is up to 0.8
    GiB a CPU of what the driver has just freed, and the driver's own number leaves it out."""
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0] + cache._cpu_list_bytes()


def test_rows_past_the_body_come_and_go():
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.bfloat16, device="cuda")
    address = x.data_ptr()
    assert x.shape == (32816, 5120) and not x.any()
    x.fill_(3)
    tail = prompt_memory.mapped_tail_bytes()
    assert tail > 270 << 20
    before = free()
    prompt_memory.unmap_tails()
    assert free() - before > tail * 0.9 and prompt_memory.mapped_tail_bytes() == 0
    assert (x[:BODY_ROWS] == 3).all()  # small steps keep their rows
    x[:BODY_ROWS].fill_(4)
    prompt_memory.map_tails()
    prompt_memory.map_tails()
    assert x.data_ptr() == address
    assert (x[:BODY_ROWS] == 4).all()
    # The first map granule after the body's last row may keep its old values.
    assert not x[BODY_ROWS + 256 :].any()


def test_rows_past_a_usual_chunk_have_memory_only_for_a_long_one(monkeypatch):
    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", lambda: sizes)
    x = prompt_memory.chunk_buffer(61488, 5120, dtype=torch.bfloat16, device="cuda", fill=7)
    address, (buffer,) = x.data_ptr(), prompt_memory._buffers
    everything = buffer.array().end
    torch.cuda.synchronize()
    prompt_memory.unmap_tails(32816)
    usual = buffer.array().end
    assert 32816 * 10240 <= usual < everything - (250 << 20)
    x[:32816].fill_(3)
    prompt_memory.map_tails(61440)
    assert buffer.array().end == everything and x.data_ptr() == address
    assert (x[:32816] == 3).all() and (x[32816 + 256 :] == 7).all()
    prompt_memory.unmap_tails()
    assert (x[:BODY_ROWS] == 3).all() and prompt_memory.mapped_tail_bytes() == 0
    prompt_memory.map_tails(5000)  # any chunk of up to the usual size
    assert buffer.array().end == usual
    prompt_memory.map_tails(100)  # never less
    assert buffer.array().end == usual


def test_a_workspace_gives_a_chunk_what_it_asks_for(monkeypatch):
    """Its need may not go by the rows, so the share of a usual chunk is only where it starts."""
    from vllm.v1.worker import workspace

    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", lambda: sizes)
    manager = workspace.WorkspaceManager(torch.device("cuda:0"))
    monkeypatch.setattr(workspace, "_manager", manager)
    (big,) = manager.get_simultaneous(((300 << 20,), torch.uint8))
    del big
    prompt_memory.back_workspaces()
    (buffer,) = prompt_memory._buffers
    prompt_memory.unmap_tails(32816)
    assert buffer.array().end < 170 << 20
    manager.lock()
    (a,) = manager.get_simultaneous(((280 << 20,), torch.uint8))
    a.fill_(5)
    assert (a == 5).all()
    prompt_memory.unmap_tails()
    assert prompt_memory.mapped_tail_bytes() == 0


def test_a_captured_graph_keeps_working_on_the_first_rows():
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    y = torch.zeros(5120, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y.copy_(x[:256].sum(0))
    for value in (1.0, 2.0):
        prompt_memory.unmap_tails()
        x[:256].fill_(value)
        graph.replay()
        torch.cuda.synchronize()
        assert (y == 256 * value).all()
        prompt_memory.map_tails()
        graph.replay()
        torch.cuda.synchronize()
        assert (y == 256 * value).all()


def test_small_buffers_and_other_shapes_stay_ordinary(monkeypatch):
    assert not prompt_memory.chunk_buffer(32816, dtype=torch.int32, device="cuda").any()
    monkeypatch.setattr(prompt_memory, "enabled", lambda: False)
    x = prompt_memory.chunk_buffer(32816, 512, dtype=torch.int32, device="cuda", fill=7)
    assert (x == 7).all() and not prompt_memory._buffers


def test_a_dropped_buffer_frees_its_memory():
    before = free()
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    assert before - free() > 600 << 20
    del x
    assert before - free() < 16 << 20
    prompt_memory.map_tails()
    assert not prompt_memory._buffers


def _pool_with_a_tail(nbytes: int):
    """A slot pool that has only the memory of its last slots."""
    pool = object.__new__(cache.GlobalExpertSlotPool)
    pool.device = torch.device("cuda:0")
    slots = nbytes // cache.MAP_GRANULE + 1
    pool.lent_slots, pool.total_slots, pool.mapped_slots = 0, slots, slots
    pool._empty_slots = pool._open_slots = lambda first, end: None
    pool._mapped_arrays = [
        cache._MappedDeviceArray(slots * cache.MAP_GRANULE, (cache.MAP_GRANULE,), 0)
    ]
    pool._mapped_arrays[0].map_to(slots * cache.MAP_GRANULE)
    return pool


def _release(pool) -> None:
    pool._release_memory(1, 32816)
    assert pool._mapped_arrays[0].end == cache.MAP_GRANULE


def _take_back(pool) -> bool:
    back = pool._take_memory_back(pool.total_slots)
    assert back == (pool._mapped_arrays[0].end == pool._mapped_arrays[0].size)
    return back


def test_long_prompts_leave_no_memory_on_other_cpus():
    """The thread may run on any CPU when a prompt starts and on another when it ends."""
    allowed = os.sched_getaffinity(0)
    pool = _pool_with_a_tail(2 << 30)
    buffers = [
        prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
        for _ in range(3)
    ]
    prompt_memory.unmap_tails()
    torch.cuda.empty_cache()  # as the first move does
    time.sleep(1.5)  # the kernel adds up its counters once a second
    before, on_lists = free(), cache._cpu_list_bytes()
    cpus = sorted(allowed)
    try:
        for i, cpu in enumerate(cpus):
            os.sched_setaffinity(0, {cpu})
            _release(pool)
            assert prompt_memory.mapped_tail_bytes() > 1600 << 20
            os.sched_setaffinity(0, {cpus[(i + 7) % len(cpus)]})
            assert _take_back(pool)
            assert os.sched_getaffinity(0) == {cpus[(i + 7) % len(cpus)]}
    finally:
        os.sched_setaffinity(0, allowed)
    more = cache._cpu_list_bytes() - on_lists
    at_once = before - free()
    time.sleep(1.5)
    lost = before - free()
    print(f"MiB: {more >> 20} more on the lists, {at_once >> 20} missing at once, {lost >> 20} after 1.5 s")
    assert more < 128 << 20
    assert lost < 64 << 20
    del buffers


def _another_cpu_if_allowed() -> None:
    """What the scheduler may do to a thread at any time."""
    allowed = os.sched_getaffinity(0)
    others = sorted(allowed - {ctypes.CDLL(None).sched_getcpu()})
    if others:
        os.sched_setaffinity(0, {others[-1]})
        os.sched_setaffinity(0, allowed)


def test_the_slots_get_their_memory_back_if_the_scheduler_moves_the_thread(monkeypatch):
    """With 64 KiB pages, 0.7 GiB used to stay behind and the slots were refused their memory."""
    pool = _pool_with_a_tail(2 << 30)
    buffers = [
        prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
        for _ in range(3)
    ]
    prompt_memory.unmap_tails()
    pool._mapped_arrays[0].map_to(0)
    pool._mapped_arrays[0].map_to(pool._mapped_arrays[0].size)
    # All but 0.3 GiB of what is available now has to stay available.
    room = cache._mem_available_bytes() - (300 << 20)
    monkeypatch.setattr(cache, "MEMORY_BACK_MIN_AVAILABLE", room)
    map_tails = prompt_memory.map_tails

    def moved_before_the_buffers_take_their_memory(rows):
        _another_cpu_if_allowed()
        map_tails(rows)

    monkeypatch.setattr(prompt_memory, "map_tails", moved_before_the_buffers_take_their_memory)
    _release(pool)
    assert _take_back(pool)
    del buffers


def test_the_thread_gets_its_cpus_back_even_if_a_move_fails(monkeypatch):
    def cpus_of_all_threads():
        return {int(tid): os.sched_getaffinity(int(tid)) for tid in os.listdir("/proc/self/task")}

    def left_on_one_cpu(before):
        return {t for t, cpus in cpus_of_all_threads().items() if cpus != before.get(t, some)}

    allowed = os.sched_getaffinity(0)
    some = set(sorted(allowed)[-3:])  # not all: exactly these have to come back
    os.sched_setaffinity(0, some)
    try:
        pool = _pool_with_a_tail(64 << 20)
        before, seen = cpus_of_all_threads(), []
        monkeypatch.setattr(cache, "MEMORY_BACK_MIN_AVAILABLE", 0)
        _release(pool)
        assert _take_back(pool)
        assert not left_on_one_cpu(before)  # nor a thread that started meanwhile

        def fails(rows):
            seen.append(os.sched_getaffinity(0))
            raise RuntimeError("no memory")

        monkeypatch.setattr(prompt_memory, "map_tails", fails)
        monkeypatch.setattr(prompt_memory, "unmap_tails", fails)
        for move in (_release, _take_back):
            with pytest.raises(RuntimeError, match="no memory"):
                move(pool)
            assert len(seen.pop()) == 1 and os.sched_getaffinity(0) == some
        assert not left_on_one_cpu(before)
    finally:
        os.sched_setaffinity(0, allowed)


def test_the_slots_count_what_waits_for_their_cpu(monkeypatch):
    pool = _pool_with_a_tail(1 << 30)
    _release(pool)
    room = cache.MEMORY_BACK_MIN_AVAILABLE + (1 << 30)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: room - (100 << 20))
    waits = {"bytes": 50 << 20}
    monkeypatch.setattr(cache, "_cpu_list_bytes", lambda cpu=None: waits["bytes"])
    assert not _take_back(pool)
    waits["bytes"] = 150 << 20
    assert _take_back(pool)


def test_a_workspace_keeps_what_small_steps_and_graphs_ask_for(monkeypatch):
    from vllm.v1.worker import workspace

    manager = workspace.WorkspaceManager(torch.device("cuda:0"))
    monkeypatch.setattr(workspace, "_manager", manager)
    (big,) = manager.get_simultaneous(((300 << 20,), torch.uint8))
    del big
    prompt_memory.back_workspaces()
    prompt_memory.unmap_tails()  # the slots take their memory before the capture
    backed = manager._current_workspaces[0].data_ptr()
    prompt_memory.back_workspaces()
    assert manager._current_workspaces[0].data_ptr() == backed
    manager.lock()
    graph = torch.cuda.CUDAGraph()
    out = torch.zeros(1, device="cuda")
    with torch.cuda.graph(graph):
        (a,) = manager.get_simultaneous(((5 << 20,), torch.float32))
        a.fill_(1)
        out.copy_(a.sum())
    prompt_memory.map_tails()
    before = free()
    prompt_memory.unmap_tails()
    assert free() - before > 250 << 20
    graph.replay()
    torch.cuda.synchronize()
    assert out.item() == 5 << 20
    (b,) = manager.get_simultaneous(((40 << 20,), torch.uint8))  # a larger small step
    b.fill_(9)
    assert (b == 9).all()
    prompt_memory.map_tails()
    (c,) = manager.get_simultaneous(((300 << 20,), torch.uint8))
    c.fill_(2)
    assert (c == 2).all()
    with pytest.raises(AssertionError):
        manager.get_simultaneous(((400 << 20,), torch.uint8))


def test_the_runner_backs_the_workspaces_before_it_captures(monkeypatch):
    """vLLM's runner has its own capture_model, which hides the mixin's."""
    from spark_ds41.runner import mixin

    calls = []
    monkeypatch.setattr(prompt_memory, "back_workspaces", lambda: calls.append("back"))

    class Runner(mixin.SparkModelRunnerMixin):
        def needs_cudagraph_capture(self):
            return True

        def capture_model(self, *, profile_only=False):
            calls.append("capture")
            return 0

    Runner().capture_model(profile_only=True)
    assert calls == ["capture"]
    Runner().capture_model()
    assert calls == ["capture", "back", "capture"]


def test_layers_of_a_slot_pool_share_the_ticket_scratch(monkeypatch):
    from types import SimpleNamespace

    from spark_ds41.tilelang import moe

    monkeypatch.setattr(moe, "_pool_ticket_buffers", None)

    def layer(slot_map):
        plan = SimpleNamespace(
            slot_map=slot_map, max_rows=32816, _l2_band_fp32=None, _l2_tickets=None, _l2_work_ctrs=None
        )
        return moe.MoeExpertsV41Plan._ensure_l2_ticket_buffers(
            plan, 600, 16, torch.device("cuda:0")
        )

    (band, tickets, _), (band2, tickets2, _) = layer(True), layer(True)
    assert band.shape == (600, 256) and not tickets.view(torch.int32).any()
    assert (band.data_ptr(), tickets.data_ptr()) == (band2.data_ptr(), tickets2.data_ptr())
    assert prompt_memory.mapped_tail_bytes() > 24 << 20
    (own, _, _), (own2, _, _) = layer(False), layer(False)
    assert own.data_ptr() != own2.data_ptr()
