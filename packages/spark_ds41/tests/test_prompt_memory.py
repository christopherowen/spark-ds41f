"""Buffers whose rows past the first ``BODY_ROWS`` have memory only during long prompts."""

import ctypes
import functools
import os
import time
import traceback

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
    monkeypatch.setattr(prompt_memory, "_trimmers", [])
    # Not those of an engine that an earlier test configured.
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", cluster_features.ChunkSizes)


def free() -> int:
    """Free memory with what Linux holds back for its CPUs: with 64 KiB pages that is up to 0.8
    GiB a CPU of what the driver has just freed, and the driver's own number leaves it out."""
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0] + cache.cpu_list_bytes()


def compares_free_memory(test):
    """For a test that reads ``free()`` before and after: that is the memory of the whole node,
    so another container breaks the comparison. If the test fails and that memory then also moves
    without it, the test is skipped with what failed and by how much the memory moved: run this
    file alone on the node. If the memory stands still, the test fails."""

    @functools.wraps(test)
    def run(*args, **kwargs):
        try:
            test(*args, **kwargs)
        except AssertionError as error:
            failed = traceback.extract_tb(error.__traceback__)[-1].line
            seen = []
            for _ in range(40):
                seen.append(free())
                time.sleep(0.05)
            if (moved := max(seen) - min(seen)) < 8 << 20:
                raise
            pytest.skip(
                f"NOT CHECKED, run this file alone: '{failed}' failed, and the node's free memory "
                f"moved by {moved >> 20} MiB in 2 s without this test"
            )

    return run


def test_a_real_loss_is_never_skipped(monkeypatch):
    """Only memory that moves without the test excuses it."""
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    now = [8 << 30]

    @compares_free_memory
    def loses(mib):
        assert mib == 0

    monkeypatch.setitem(globals(), "free", lambda: now[0])
    loses(0)
    with pytest.raises(AssertionError):
        loses(1000)

    def moving():
        now[0] -= 1 << 20
        return now[0]

    monkeypatch.setitem(globals(), "free", moving)
    loses(0)
    with pytest.raises(pytest.skip.Exception, match="'assert mib == 0' failed.* 39 MiB"):
        loses(1000)


@compares_free_memory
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
    prompt_memory.map_tails(40000)  # a little more than a usual chunk gets a little more
    assert 40000 * 10240 <= buffer.array().end <= 41008 * 10240 + (2 << 20)
    prompt_memory.unmap_tails(32816)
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


@compares_free_memory
def test_a_dropped_buffer_frees_its_memory():
    before = free()
    x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    assert before - free() > 600 << 20
    del x
    assert before - free() < 16 << 20
    prompt_memory.map_tails()
    assert not prompt_memory._buffers


def test_a_buffer_may_be_dropped_while_the_gpu_writes_it():
    """Its memory used to go at once: an illegal address, after which no GPU call works."""
    for _ in range(3):
        x = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
        for value in range(20):
            x.fill_(value)
        del x
        torch.cuda.synchronize()


def _pool_with_a_tail(nbytes: int):
    """A slot pool that has only the memory of its last slots."""
    pool = object.__new__(cache.GlobalExpertSlotPool)
    pool.device = torch.device("cuda:0")
    pool.lent_slots, pool.memory_slots, pool.total_slots, pool.mapped_slots = 0, 1, 2, 2
    pool._empty_slots = pool._open_slots = lambda first, end: None
    pool._mapped_arrays = [cache._MappedDeviceArray(2 * nbytes, [nbytes], 0)]
    pool._mapped_arrays[0].map_to(2 * nbytes)
    return pool


@compares_free_memory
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
    before, on_lists = free(), cache.cpu_list_bytes()
    cpus = sorted(allowed)
    try:
        for i, cpu in enumerate(cpus):
            os.sched_setaffinity(0, {cpu})
            pool._release_memory(1, 32816)
            assert prompt_memory.mapped_tail_bytes() > 1600 << 20
            os.sched_setaffinity(0, {cpus[(i + 7) % len(cpus)]})
            assert pool._take_memory_back(2)
            assert os.sched_getaffinity(0) == {cpus[(i + 7) % len(cpus)]}
    finally:
        os.sched_setaffinity(0, allowed)
    more = cache.cpu_list_bytes() - on_lists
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
    pool._mapped_arrays[0].map_to(4 << 30)
    # All but 0.3 GiB of what is available now has to stay available.
    room = cache._mem_available_bytes() - (300 << 20)
    monkeypatch.setattr(cache, "MEMORY_BACK_MIN_AVAILABLE", room)
    map_tails = prompt_memory.map_tails

    def moved_before_the_buffers_take_their_memory(rows):
        _another_cpu_if_allowed()
        map_tails(rows)

    monkeypatch.setattr(prompt_memory, "map_tails", moved_before_the_buffers_take_their_memory)
    pool._release_memory(1, 32816)
    assert pool._take_memory_back(2)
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
        pool._release_memory(1, 32816)
        assert pool._take_memory_back(2)
        assert not left_on_one_cpu(before)  # nor a thread that started meanwhile

        def fails(rows):
            seen.append(os.sched_getaffinity(0))
            raise RuntimeError("no memory")

        monkeypatch.setattr(prompt_memory, "map_tails", fails)
        monkeypatch.setattr(prompt_memory, "unmap_tails", fails)
        for move in (lambda: pool._release_memory(1, 32816), lambda: pool._take_memory_back(2)):
            with pytest.raises(RuntimeError, match="no memory"):
                move()
            assert len(seen.pop()) == 1 and os.sched_getaffinity(0) == some
            assert pool.mapped_slots == 1  # the last slot's memory is gone
        assert not left_on_one_cpu(before)
    finally:
        os.sched_setaffinity(0, allowed)


def test_the_slots_count_what_waits_for_their_cpu(monkeypatch):
    pool = _pool_with_a_tail(1 << 30)
    pool._release_memory(1, 32816)
    room = cache.MEMORY_BACK_MIN_AVAILABLE + (1 << 30)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: room - (100 << 20))
    waits = {"bytes": 50 << 20}
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: waits["bytes"])
    assert not pool._take_memory_back(2) and not pool._mapped_arrays[0].tail_mapped
    waits["bytes"] = 150 << 20
    assert pool._take_memory_back(2) and pool._mapped_arrays[0].tail_mapped


def test_the_slots_bring_other_cpus_lists_back_if_that_decides(monkeypatch):
    """One Spark after a prompt of nearly the full context, 2026-12-29: 10.17 GiB available,
    7.22 needed, 0.11 on the lists of other CPUs, and 563 slots stayed without memory."""
    pool = _pool_with_a_tail(1 << 30)
    pool._release_memory(1, 32816)
    room = cache.MEMORY_BACK_MIN_AVAILABLE + (1 << 30)
    memory = {"shared": room - (50 << 20), "own": 0, "others": 40 << 20}
    emptied = []

    def lists(cpu=None):
        return memory["own"] + (memory["others"] if cpu is None else 0)

    def empty():
        emptied.append(memory["others"])
        memory["shared"] += memory["others"]
        memory["others"] = 0
        return emptied[-1]

    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: memory["shared"])
    monkeypatch.setattr(cache, "cpu_list_bytes", lists)
    monkeypatch.setattr(cache, "empty_cpu_lists", empty)
    assert not pool._take_memory_back(2) and not emptied  # it would not be enough
    memory["others"] = 60 << 20
    assert pool._take_memory_back(2) and emptied == [60 << 20]
    assert pool._mapped_arrays[0].tail_mapped and pool.mapped_slots == pool.total_slots
    pool._release_memory(1, 32816)
    memory.update(shared=room, others=60 << 20)
    assert pool._take_memory_back(2) and len(emptied) == 1  # there was enough without them


@compares_free_memory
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
    from spark_ds41.worker import mixin as worker

    calls = []
    monkeypatch.setattr(prompt_memory, "back_workspaces", lambda: calls.append("back"))
    monkeypatch.setattr(worker, "move_program_copies", lambda config: calls.append(config))

    class Runner(mixin.SparkModelRunnerMixin):
        vllm_config = "config"

        def needs_cudagraph_capture(self):
            return True

        def capture_model(self, *, profile_only=False):
            calls.append("capture")
            return 0

    Runner().capture_model(profile_only=True)
    assert calls == ["capture"]
    Runner().capture_model()
    assert calls == ["capture", "config", "back", "capture"]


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


def _locked_bytes() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) << 10 for line in f if line.startswith("VmLck"))


def test_host_rows_past_the_body_come_and_go():
    device = torch.device("cuda", 0)
    assert prompt_memory.host_rows(BODY_ROWS * 24 + 100, 256, 24, device) is None
    rows = prompt_memory.host_rows(32816 * 24, 256, 24, device)
    body = BODY_ROWS * 24
    assert rows.device_view.device == device and rows.device_view.shape == (32816 * 24, 256)
    held = _locked_bytes()
    rows.host[:body].fill_(3)
    prompt_memory.map_tails()
    rows.host[body:].fill_(5)
    assert (rows.device_view[:body] == 3).all() and (rows.device_view[body:] == 5).all()
    tail = prompt_memory.mapped_tail_bytes()
    assert tail > 160 << 20
    assert _locked_bytes() - held == rows.size - rows.body  # kernels read the tail too
    torch.cuda.synchronize()
    prompt_memory.unmap_tails()
    assert prompt_memory.mapped_tail_bytes() == 0 and _locked_bytes() == held
    assert (rows.device_view[:body] == 3).all()
    prompt_memory.map_tails()
    # The huge page that holds the body's last row keeps its old values.
    assert not rows.host[body + (2 << 20) // 256 :].any()
    rows.close()
    rows.close()


def test_a_trim_is_forgotten_with_its_owner():
    calls = []

    class Owner:
        def trim(self):
            calls.append(1)

    owner = Owner()
    prompt_memory.trim_after_prompts(owner.trim)
    prompt_memory.trim()
    del owner
    prompt_memory.trim()
    assert calls == [1]
