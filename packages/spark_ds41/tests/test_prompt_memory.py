"""Buffers whose rows past the first ``BODY_ROWS`` have memory only during long prompts."""

import ctypes
import functools
import os
import subprocess
import sys
import threading
import time
import traceback

import pytest
import torch

from spark_ds41 import cluster_features, prompt_memory
from spark_ds41.expert_slots import cache
from spark_ds41.prompt_memory import BODY_ROWS
from spark_ds41.worker.cpu_affinity import partition_cpu_affinity

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setattr(prompt_memory, "enabled", lambda: True)
    monkeypatch.setattr(prompt_memory, "_buffers", [])
    monkeypatch.setattr(prompt_memory, "_trimmers", [])
    # Not those of an engine that an earlier test configured.
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", cluster_features.ChunkSizes)


_lists = cache.cpu_list_bytes  # a test may replace what the engine reads


def free() -> int:
    """Free memory with what Linux holds back for its CPUs: with 64 KiB pages that is up to 0.8
    GiB a CPU of what the driver has just freed, and the driver's own number leaves it out."""
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0] + _lists()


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


def test_each_slot_loan_backs_its_whole_row_band(monkeypatch):
    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", lambda: sizes)
    x = prompt_memory.chunk_buffer(61488, 5120, dtype=torch.bfloat16, device="cuda")
    (buffer,) = prompt_memory._buffers
    array = buffer.array()
    prompt_memory.unmap_tails()
    prompt_memory.map_tails(BODY_ROWS - 1)
    assert array.end == array.body
    begin = BODY_ROWS
    for stop in sizes.row_marks():
        expected = array.end_for(stop * x.stride(0) * x.element_size())
        for rows in (begin, begin + 1, stop - 1, stop):
            prompt_memory.unmap_tails()
            prompt_memory.map_tails(rows)
            assert array.end == expected
            # A larger step in that band reuses this allocation without another map.
            x[stop - 1].fill_(3)
            assert bool((x[stop - 1] == 3).all())
            prompt_memory.map_tails()
            prompt_memory.unmap_tails(rows)
            assert array.end == expected
        begin = stop + 1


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
    """A pool of two slots of ``nbytes``. The last one may lend its memory."""
    torch.cuda.init()
    pool = object.__new__(cache.GlobalExpertSlotPool)
    pool.device = torch.device("cuda:0")
    pool.lent_slots, pool.memory_slots, pool.total_slots, pool.mapped_slots = 0, 1, 2, 2
    pool._memory_was_short = pool._lent_to_step = False
    pool.guard_bytes, pool.memory_to_leave = 2 << 30, cache.memory_beside_slots(2 << 30)
    pool._cached, pool._cache_step = False, None
    pool._cache_need = pool._cache_rows = 0
    pool._slot_parts = [1, 2]
    pool._empty_slots = pool._open_slots = lambda first, end: None
    pool._mapped_arrays = [cache._MappedDeviceArray(2 * nbytes, [nbytes], 0)]
    pool._mapped_arrays[0].map_to(2 * nbytes)
    return pool


def _take_back(pool) -> bool:
    """All parts at once, as while nothing runs."""
    took = pool._take_memory_back(pool.total_slots)
    while pool._parts_back:
        pool._start_part(beside=False)
        pool._finish_part()
    return took


@compares_free_memory
def test_long_prompts_leave_no_memory_on_other_cpus():
    """The thread may run on any CPU when a prompt starts and on another when it ends."""
    allowed = os.sched_getaffinity(0)
    pool = _pool_with_a_tail(2 << 30)
    buffers = [
        prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
        for _ in range(3)
    ]
    torch.cuda.synchronize()  # their first fill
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
            assert _take_back(pool)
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
    torch.cuda.synchronize()  # their first fill
    prompt_memory.unmap_tails()
    pool._mapped_arrays[0].map_to(0)
    pool._mapped_arrays[0].map_to(4 << 30)
    # All but 0.3 GiB of what is available now has to stay available.
    room = cache._mem_available_bytes() - (300 << 20)
    pool.memory_to_leave = room
    map_tails = prompt_memory.map_tails

    def moved_before_the_buffers_take_their_memory(rows):
        _another_cpu_if_allowed()
        map_tails(rows)

    monkeypatch.setattr(prompt_memory, "map_tails", moved_before_the_buffers_take_their_memory)
    pool._release_memory(1, 32816)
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
        pool.memory_to_leave = 0
        pool._release_memory(1, 32816)
        assert _take_back(pool)
        assert not left_on_one_cpu(before)  # nor a thread that started meanwhile

        def fails(rows):
            seen.append(os.sched_getaffinity(0))
            raise RuntimeError("no memory")

        monkeypatch.setattr(prompt_memory, "map_tails", fails)
        monkeypatch.setattr(prompt_memory, "unmap_tails", fails)
        for move in (lambda: pool._release_memory(1, 32816), lambda: _take_back(pool)):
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
    room = pool.memory_to_leave + (1 << 30)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: room - (100 << 20))
    waits = {"bytes": 50 << 20}
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: waits["bytes"])
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    assert not _take_back(pool) and not pool._mapped_arrays[0].tail_mapped
    waits["bytes"] = 150 << 20
    assert _take_back(pool) and pool._mapped_arrays[0].tail_mapped


def _pool_of_slots(slot: int, slots: int, lent: int):
    """A pool of ``slots`` with memory of their own in two arrays, and no experts. It writes down
    which slots it empties and opens."""
    torch.cuda.init()
    pool = object.__new__(cache.GlobalExpertSlotPool)
    pool.device, pool._allocated, pool.pause_first_fill = torch.device("cuda:0"), True, lambda: None
    pool.total_slots, pool.memory_slots, pool.lent_slots, pool._small_steps = slots, lent, 0, 0
    pool._chunk_row_marks, pool._memory_slots_by_mark = (), [lent]
    pool._spare_buffer_rows = pool._prompt_open = pool.starting = False
    pool.mapped_slots = first = slots - lent
    pool._slot_parts, pool._lent_to_step, pool._memory_was_short = [first], False, False
    pool.guard_bytes, pool.memory_to_leave = 2 << 30, cache.memory_beside_slots(2 << 30)
    pool._cached, pool._cache_step = False, None
    pool._cache_need = pool._cache_rows = 0
    pool._prompt_rows = pool._peak_rows = pool._prompt_used = pool._prompt_reserved = 0
    pool._prompt_peaks = {}
    pool.opened, pool.emptied = [], []

    def open_slots(first: int, end: int) -> None:  # parts one after the other as one
        if pool.opened and pool.opened[-1][1] == first and pool._slot_parts[-1] == end:
            first = pool.opened.pop()[0]
        pool.opened.append((first, end))

    pool._open_slots = open_slots
    pool._empty_slots = lambda first, end: pool.emptied.append((first, end))
    pool._mapped_arrays = [
        cache._MappedDeviceArray(slots * size, [first * size], 0) for size in (slot - (1 << 20), 1 << 20)
    ]
    return pool


def test_slot_returns_keep_chunk_cuts_and_drop_obsolete_partial_cuts():
    """A partial return must not let a later long prompt unmap a live slot."""
    mib = 1 << 20
    array = cache._MappedDeviceArray(96 * mib, [24 * mib, 48 * mib, 72 * mib], 0)
    memory = torch.as_tensor(array, device="cuda")
    memory[:24 * mib].fill_(11)
    original = list(array.marks)
    for boundary in (76, 80, 90):
        array.map_tail(boundary * mib)
        assert array.end == boundary * mib
        assert array.missing_bytes(array.size) == (96 - boundary) * mib
        memory[24 * mib:array.end].fill_(29)
        torch.cuda.synchronize()
        array.unmap_tail(48 * mib)
        assert array.marks == original and array.end == 48 * mib
        assert bool((memory[24 * mib:48 * mib] == 29).all())
        array.unmap_tail(24 * mib)
        assert bool((memory[:24 * mib] == 11).all())
        assert array.end == array.body and not array.tail_mapped


def _small_steps(pool, n: int) -> None:
    """``n`` steps, and those beside which the slots get the memory that the ``n`` planned."""
    for _ in range(n):
        pool.prepare_memory(1, prompt_under_way=False)
    while pool._part is not None or pool._parts_back:
        pool.prepare_memory(1, prompt_under_way=False)


@pytest.mark.parametrize("rows", [1024, 4000])
@compares_free_memory
def test_a_step_below_the_body_after_a_long_prompt_uses_slots_memory(rows):
    """PyTorch's 0.8 GiB for such a step used to come on top of all the slots, and to stay."""
    slot, slots, lent = 15 << 20, 160, 100
    pool = _pool_of_slots(slot, slots, lent)
    buffer = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    # The largest tensors of a step of 4,040 rows on one Spark.
    sizes = [int(mib * 2**20) for mib in (157.8, 157.8, 197.3, 39.5, 157.8)]
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    assert pool.mapped_slots == slots
    torch.cuda.empty_cache()
    before = free()
    for _ in range(2):
        pool.prepare_memory(30000, prompt_under_way=False)
        assert pool.mapped_slots == slots - lent and prompt_memory.mapped_tail_bytes() > 0
        _small_steps(pool, cache.MEMORY_BACK_STEPS)
        assert pool.mapped_slots == slots and prompt_memory.mapped_tail_bytes() == 0
        for _ in range(2):  # the second prompt comes before the slots have their memory back
            pool.prepare_memory(rows, prompt_under_way=False)
            hidden = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in sizes]
            assert before - free() < 64 << 20
            assert slots - lent < pool.mapped_slots < slots and pool.emptied[-1] == (pool.mapped_slots, slots)
            del hidden
            _small_steps(pool, cache.MEMORY_BACK_STEPS - 1)
        lends = pool.mapped_slots
        _small_steps(pool, 1)
        assert pool.mapped_slots == slots and pool.opened[-1] == (lends, slots)
        for array in pool._mapped_arrays:
            torch.as_tensor(array, device="cuda").fill_(1)  # an address without memory fails here
        torch.cuda.synchronize()
        assert abs(before - free()) < 64 << 20
    # A long prompt right after such a step takes the rest.
    pool.prepare_memory(rows, prompt_under_way=False)
    pool.prepare_memory(4096, prompt_under_way=False)
    assert pool.mapped_slots == slots - lent and pool.emptied[-1] == (slots - lent, lends)
    assert prompt_memory.mapped_tail_bytes() > 0
    torch.cuda.synchronize()  # the buffer is filled again
    del buffer


def test_a_step_after_a_short_return_takes_what_a_step_needs():
    """One Spark, 2027-01-01: 5 of 53 slots stayed without memory. The next prompt of 1,164 tokens
    found no end near what it takes, emptied all 563 and took 0.8 s longer to read experts again."""
    slots, lent = 200, 160
    pool = _pool_of_slots(15 << 20, slots, lent)
    fit = {"slots": slots}
    pool._slots_that_fit = lambda cpu, wanted=None: fit["slots"]
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    step = pool._step_slots()
    for short in (5, 2, 5, 0, 20, 30, 12, 0):
        before = pool.mapped_slots
        pool.prepare_memory(1164, prompt_under_way=False)
        assert step <= before - pool.mapped_slots < step + cache.STEP_PART_SLOTS
        fit["slots"] = slots - short
        _small_steps(pool, cache.MEMORY_BACK_STEPS)
        assert pool.mapped_slots == slots - short
        for array in pool._mapped_arrays:  # an address without memory fails here
            size = array.nbytes // slots * pool.mapped_slots
            torch.as_tensor(array, device="cuda")[:size].fill_(1)
        torch.cuda.synchronize()
    pool.prepare_memory(4096, prompt_under_way=False)  # a long prompt still takes all of them
    assert pool.mapped_slots == slots - lent


def test_an_image_has_room_beside_slots_that_lend_memory(monkeypatch):
    """The slots leave about 3.5 GiB available, and the vision tower takes 3 of them: without a loan
    the guard, at 2 GiB, would stop the engine."""
    slot, slots, lent, gib = 15 << 20, 400, 300, 1 << 30
    pool = _pool_of_slots(slot, slots, lent)
    buffer = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    pool._slots_that_fit = lambda cpu, wanted=None: slots
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    rest = [8 * gib]
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: rest[0] + (slots - pool.mapped_slots) * slot)
    pool.before_images()
    assert pool.mapped_slots == slots  # there is enough
    rest[0] = 7 * gib // 2
    least = pool.guard_bytes + cache.COUNT_TAKES + cache.MEMORY_MARGIN
    for _ in range(2):
        pool.before_images()
        mapped = pool.mapped_slots
        assert slots - mapped == pool._step_slots(cache.IMAGE_MEMORY)
        assert cache._mem_available_bytes() - cache.IMAGE_MEMORY >= least
        pool.after_images()
        pool.before_images()  # a second image finds the room
        pool.prepare_memory(1042, prompt_under_way=False)  # and so do the tokens of both
        assert pool.mapped_slots == mapped
        _small_steps(pool, cache.MEMORY_BACK_STEPS)
        assert pool.mapped_slots == slots
        for array in pool._mapped_arrays:  # an address without memory fails here
            torch.as_tensor(array, device="cuda").fill_(1)
        torch.cuda.synchronize()
    pool.before_images()
    pool.prepare_memory(8336, prompt_under_way=False)  # eight images are a long prompt
    assert pool.mapped_slots == slots - lent and prompt_memory.mapped_tail_bytes() > 0
    pool.before_images()
    assert pool.mapped_slots == slots - lent and prompt_memory.mapped_tail_bytes() > 0
    torch.cuda.synchronize()  # the buffer is filled again
    # Two Sparks, 2027-01-01: the images of two steps took all that the slots lend. The long step
    # after them found nothing to lend, its buffers got no memory, and the engine ended.
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    assert pool.mapped_slots == slots and prompt_memory.mapped_tail_bytes() == 0
    rest[0] = 2 * gib
    pool.before_images()
    pool.prepare_memory(1042, prompt_under_way=False)
    pool.before_images()
    assert pool.mapped_slots == slots - lent and prompt_memory.mapped_tail_bytes() == 0
    pool.prepare_memory(7294, prompt_under_way=False)
    assert pool.mapped_slots == slots - lent and prompt_memory.mapped_tail_bytes() > 0
    buffer[:7294].copy_(torch.ones(7294, 5120, device="cuda"))  # the engine's failed copy
    torch.cuda.synchronize()
    del buffer


def test_a_smaller_prompt_after_a_long_chunk_releases_unused_blocks(monkeypatch):
    sizes = cluster_features.ChunkSizes(32768, 61440, 32816, 61488)
    monkeypatch.setattr(cluster_features, "get_chunk_sizes", lambda: sizes)
    slot = 4 << 20
    pool = _pool_of_slots(slot, 16, 4)
    pool._chunk_row_marks = sizes.row_marks()
    pool._memory_slots_by_mark = list(range(4, 12))
    slots = cache._MappedDeviceArray(16 * slot, [i * slot for i in range(5, 13)], 0)
    slots.map_to(pool.mapped_slots * slot)
    pool._mapped_arrays = [slots]
    x = prompt_memory.chunk_buffer(61488, 1024, dtype=torch.bfloat16, device="cuda", fill=7)
    (buffer,) = prompt_memory._buffers
    array = buffer.array()
    prompt_memory.unmap_tails()
    pool.prepare_memory(55275, prompt_under_way=False, prompt=True)
    first = array.end
    pool.end_long_chunk(55275)
    assert pool.mapped_slots == 12 and array.end == first

    # This prompt still needs more than a usual chunk. It borrows one
    # more slot, but the buffers left over from 55,275 rows are too large.
    pool.prepare_memory(36341, prompt_under_way=False, prompt=True)
    assert pool.mapped_slots == 11 and slots.end == 11 * slot
    assert array.end == array.end_for(36912 * 2048) < first
    assert (x[:36341] == 7).all()
    pool.prepare_memory(61440, prompt_under_way=True, prompt=True)
    assert (x[:61440] == 7).all()


@compares_free_memory
def test_as_many_slots_as_fit_get_their_memory_back(monkeypatch):
    """Once 526 slots stayed without 6.66 GiB of memory because 0.03 GiB was missing."""
    slot, slots, lent = 15 << 20, 100, 40
    pool = _pool_of_slots(slot, slots, lent)
    opened, emptied, first = pool.opened, pool.emptied, slots - lent
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    assert pool.mapped_slots == slots
    memory = [torch.as_tensor(array, device="cuda") for array in pool._mapped_arrays]
    buffer = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()  # its first fill
    prompt_memory.unmap_tails()

    def held() -> int:
        return prompt_memory.mapped_tail_bytes() + sum(a.end for a in pool._mapped_arrays)

    room = {"available": 0, "held": 0}

    def leave(nbytes: int) -> None:  # what the slots and the buffers take from now on counts
        room.update(available=nbytes, held=held())

    monkeypatch.setattr(
        cache, "_mem_available_bytes",
        lambda: pool.memory_to_leave + room["available"] + room["held"] - held(),
    )
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: 0)
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    before = free()
    for _ in range(2):  # the second long prompt starts while some slots are without memory
        pool.prepare_memory(20000, prompt_under_way=True)
        assert pool.mapped_slots == first and emptied[-1][0] == first
        lends = prompt_memory.mapped_tail_bytes()
        assert lends > 500 << 20 and free() - before < lent * slot
        # All but 5 slots fit, with what the prompt's buffers give back.
        leave((lent - 5) * slot + (4 << 20) - lends)
        _small_steps(pool, cache.MEMORY_BACK_STEPS)
        back = pool.mapped_slots
        assert slots - 6 <= back <= slots - 5 and opened[-1] == (first, back)
        assert prompt_memory.mapped_tail_bytes() == 0
        for array, slot_rows in zip(pool._mapped_arrays, memory):
            slot_rows[: array.nbytes // slots * back].fill_(1)  # an address without memory fails here
        torch.cuda.synchronize()
        # Nothing moves, and the GPU does not stop, until enough of the others fit.
        leave(2 << 20)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("stopped the GPU"))
            _small_steps(pool, 3 * cache.MEMORY_BACK_RETRY_STEPS)
        assert pool.mapped_slots == back
    emptied.clear()
    pool.prepare_memory(4096, prompt_under_way=False)
    assert emptied == [(first, back)]  # the slots after these hold nothing
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    assert pool.mapped_slots > first
    leave(lent * slot)
    _small_steps(pool, cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == slots and opened[-1][1] == slots
    assert all(array.missing_bytes(array.size) == 0 for array in pool._mapped_arrays)
    assert abs(free() - before) < 64 << 20
    del buffer, memory


def test_the_slots_get_their_memory_back_while_nothing_runs(monkeypatch):
    """Two Sparks, 2027-01-01: at the fourth step after every prompt of 4,000 tokens or more the
    answer stood still for 0.1 to 0.15 s."""
    slot, slots, lent = 15 << 20, 100, 40
    pool = _pool_of_slots(slot, slots, lent)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: 1 << 40)
    buffer = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    pool.prepare_memory(20000, prompt_under_way=True, prompt=True)
    buffer[19000:20000] = 7  # read for the next chunk
    assert not pool._return_memory_while_idle()
    assert pool.mapped_slots == slots - lent and (buffer[19000:20000] == 7).all()
    pool.prepare_memory(20000, prompt_under_way=False, prompt=True)
    for _ in range(cache.MEMORY_BACK_STEPS - 1):  # a short answer
        pool.prepare_memory(1, prompt_under_way=False)
    assert pool.mapped_slots == slots - lent and not pool.opened
    parts = 1
    while pool._return_memory_while_idle():  # a request could come after each part
        assert slots - lent < pool.mapped_slots < slots
        parts += 1
    assert parts >= 3 and pool.mapped_slots == slots and pool.opened == [(slots - lent, slots)]
    assert prompt_memory.mapped_tail_bytes() == 0
    assert not pool._return_memory_while_idle() and len(pool.opened) == 1
    del buffer


def test_the_slots_get_their_memory_back_beside_the_steps(monkeypatch):
    """A part beside each step, and one before it while freed memory waits on this CPU's list. The
    next prompt may come at any time."""
    slot, slots, lent = 15 << 20, 100, 60
    pool = _pool_of_slots(slot, slots, lent)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: 1 << 40)
    waits = {"bytes": 0}
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: waits["bytes"])
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    buffer = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    slot_rows = torch.as_tensor(pool._mapped_arrays[0], device="cuda")
    for steps_between in (*range(1, 7), 40):
        pool.prepare_memory(20000, prompt_under_way=False, prompt=True)
        assert pool.mapped_slots == slots - lent and pool._part is None and not pool._parts_back
        buffer[:20000] = 1  # an address without memory fails here
        listed = bool(steps_between % 2)
        waits["bytes"] = cache.BACK_PART_BYTES if listed else 0
        seen = []
        for step in range(cache.MEMORY_BACK_STEPS - 1 + steps_between):
            pool.prepare_memory(1, prompt_under_way=False)
            seen.append(pool.mapped_slots)
            slot_rows[: pool.mapped_slots * slot // len(pool._mapped_arrays)] = 2
            assert pool._part is None or pool._part[0] is not None  # the other thread's
        torch.cuda.synchronize()
        most = pool._step_slots(cache.BACK_PART_BYTES)
        assert all(0 <= b - a <= most * (1 + listed) for a, b in zip(seen, seen[1:])), seen
        before = cache.MEMORY_BACK_STEPS - 1
        assert seen[:before] == [slots - lent] * before
        assert (seen[before] > slots - lent) == listed
    assert seen[-1] == slots and pool._part is None and not pool._parts_back
    # That thread keeps off the CPU of the one that runs the steps.
    (helper,) = pool._part_thread._threads
    assert os.sched_getaffinity(helper.native_id) == set(partition_cpu_affinity().worker_aux_cpus)
    # A failure in the thread reaches the next step.
    pool.prepare_memory(20000, prompt_under_way=False, prompt=True)

    def fails(nbytes):
        raise RuntimeError("no memory")

    monkeypatch.setattr(pool._mapped_arrays[0], "map_tail", fails)
    for _ in range(cache.MEMORY_BACK_STEPS):
        pool.prepare_memory(1, prompt_under_way=False)
    with pytest.raises(RuntimeError, match="no memory"):
        pool.prepare_memory(1, prompt_under_way=False)
    assert pool.mapped_slots == slots - lent and not pool._parts_back
    del buffer, slot_rows


def test_a_long_step_gives_time_for_more_parts(monkeypatch):
    """One Spark, 2027-01-02: 37 parts, and a request right after a short answer to a long prompt
    found a third of them back."""
    slot, slots, lent = 15 << 20, 100, 60
    pool = _pool_of_slots(slot, slots, lent)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: 0)
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    slot_rows = torch.as_tensor(pool._mapped_arrays[0], device="cuda")
    most = pool._step_slots(cache.BACK_PART_BYTES)
    steps = {}
    for parts_in_a_step in (0.5, 2.5, 1000):
        pool.prepare_memory(20000, prompt_under_way=False, prompt=True)
        assert pool.mapped_slots == slots - lent
        seen = [pool.mapped_slots]
        while pool.mapped_slots < slots:
            # Both change with every step and part: here the step always has time for this many.
            pool._small_step_seconds = parts_in_a_step / cache.BACK_SHARE_OF_STEP * pool._part_seconds
            pool.prepare_memory(1, prompt_under_way=False)
            slot_rows[: pool.mapped_slots * slot // len(pool._mapped_arrays)] = 2
            seen.append(pool.mapped_slots)
            assert len(seen) < 50
            if pool._part is not None and pool._part[0] is not None:
                pool._part[0].result()
        assert all(b - a <= most * max(1, parts_in_a_step) for a, b in zip(seen, seen[1:])), seen
        steps[parts_in_a_step] = len(seen) - 1 - cache.MEMORY_BACK_STEPS
    torch.cuda.synchronize()
    assert steps[1000] == 1 < steps[2.5] < steps[0.5]
    assert 0.001 <= pool._part_seconds < 1
    del slot_rows


def test_only_small_steps_say_how_long_a_step_is(monkeypatch):
    pool = _pool_of_slots(15 << 20, 100, 40)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: 1 << 40)
    pool._fill_lock, pool._steps_running, pool._idle_filling = threading.RLock(), 0, False
    for rows, prompt, pause in ((1, False, 0.02), (20000, True, 0.2), (100, True, 0.2)):
        with pool.step():
            pool.prepare_memory(rows, prompt_under_way=False, prompt=prompt)
            time.sleep(pause)
        with pool.step():  # the sampling after it, 2 ms
            pass
    assert 0.02 <= pool._small_step_seconds < 0.2


def test_an_image_after_a_long_prompt_gets_the_memory_of_its_buffers(monkeypatch):
    """The slots have lent all they can, and the buffers still have it."""
    slot, slots, lent = 15 << 20, 100, 40
    pool = _pool_of_slots(slot, slots, lent)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: pool.guard_bytes)
    buffer = prompt_memory.chunk_buffer(32816, 5120, dtype=torch.float32, device="cuda")
    pool.prepare_memory(20000, prompt_under_way=True, prompt=True)
    held = prompt_memory.mapped_tail_bytes()
    assert held > 200 << 20
    pool.before_images()  # of another request: this prompt goes on
    assert prompt_memory.mapped_tail_bytes() == held
    pool.prepare_memory(20000, prompt_under_way=False, prompt=True)
    _small_steps(pool, 1)
    pool.before_images()
    assert prompt_memory.mapped_tail_bytes() == 0 and pool.mapped_slots == slots - lent
    pool.prepare_memory(20000, prompt_under_way=False, prompt=True)
    buffer[:20000] = 1  # an address without memory fails here
    torch.cuda.synchronize()
    # A step of middle size finds all that lend empty, and takes nothing more from the slots.
    _small_steps(pool, 1)
    pool.prepare_memory(2000, prompt_under_way=False, prompt=True)
    assert pool.mapped_slots == slots - lent and pool._small_steps == 0
    assert not pool._lent_to_step
    del buffer


@compares_free_memory
def test_the_last_slots_get_no_memory_during_the_start(monkeypatch):
    """dgx1, 2026-12-29: the warm-up's fourth small step gave all slots their memory. The captures
    and the API server then took 0.87 GiB of the 3.83 that were left, and the guard, which stops
    a start below 3 GiB, ended it."""
    slot, slots, lent = 15 << 20, 100, 40
    pool = _pool_of_slots(slot, slots, lent)
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: 1 << 40)
    before, pool.starting = free(), True
    for rows in (1, 30000, 1, 2000, *[1] * 3 * cache.MEMORY_BACK_RETRY_STEPS):
        pool.prepare_memory(rows, prompt_under_way=False)
        assert pool.mapped_slots == slots - lent and not pool.opened
    assert free() > before - (64 << 20)
    pool.starting = False
    _small_steps(pool, cache.MEMORY_BACK_STEPS - 1)  # the first request
    assert pool.mapped_slots == slots - lent
    _small_steps(pool, 1)
    assert pool.mapped_slots == slots and pool.opened == [(slots - lent, slots)]


def test_the_memory_of_the_process_that_waits_for_both_servers_does_not_count(monkeypatch, tmp_path):
    """One Spark, 2027-01-01: its 1 GiB was gone right after the start. The slots left room for it
    from then on, and 5 of 53 stayed without memory."""
    monkeypatch.setattr(cache.os, "getppid", os.getpid)
    assert cache._api_server_pid() == os.getpid()  # no Rust server: the parent is the Python one
    alone = cache._processes_memory()
    server = tmp_path / "vllm-rs"
    server.symlink_to(sys.executable)
    child = subprocess.Popen([server, "-I", "-S", "-c", "import time; time.sleep(60)"])
    try:
        assert cache._api_server_pid() == child.pid
        assert cache._processes_memory() < alone * 0.75
    finally:
        child.kill()
        child.wait()
    assert cache._api_server_pid() == os.getpid()


def test_the_slots_count_for_growth_until_it_has_happened(monkeypatch):
    """dgx1, 2026-12-29: the slots took all but the memory to leave right after the start. The
    first prompts then took 0.4 GiB for good, and a count left 2.31."""
    slot, slots, lent = 15 << 20, 100, 40
    assert cache._processes_memory() > 100 << 20  # this process has loaded PyTorch
    pool = _pool_of_slots(slot, slots, lent)
    pool.starting, pool._first_fill_rest, pool._free_slots = True, [], []
    began = 3 << 30
    now = {"size": began, "there": pool.memory_to_leave + lent * slot}
    first = sum(array.missing_bytes(array.size) for array in pool._mapped_arrays)

    def available() -> int:
        missing = sum(array.missing_bytes(array.size) for array in pool._mapped_arrays)
        return now["there"] - first + missing - (now["size"] - began)

    monkeypatch.setattr(cache, "_processes_memory", lambda: now["size"])
    monkeypatch.setattr(cache, "_mem_available_bytes", available)
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: 0)
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    monkeypatch.setattr(prompt_memory, "mapped_tail_bytes", lambda: 0)
    pool.resume_first_fill()
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    back = pool.mapped_slots
    assert abs(slots - back - cache.PROCESSES_GROW / slot) <= 2
    now["size"] += cache.PROCESSES_GROW  # takes what the slots have left for it
    _small_steps(pool, 2 * cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == back and available() >= pool.memory_to_leave
    now["size"] += 100 << 20  # more growth is the margin's
    _small_steps(pool, 2 * cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == back
    now["there"] += 1 << 30
    _small_steps(pool, cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == slots


@pytest.mark.parametrize("part", ["guard", "SHORT_PROMPTS_KEEP", "COUNT_TAKES", "MEMORY_MARGIN"])
def test_the_slots_leave_what_others_take(monkeypatch, part):
    """One Spark, 2026-12-29: the slots left 3 GiB, whatever it was for. Short prompts and a count
    of a million tokens then took 0.8 of them, and the guard stops the engine below 2."""
    slot, slots, lent, guard = 15 << 20, 100, 40, 2 << 30
    there = cache.memory_beside_slots(guard) + 30 * slot
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: 0)
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    monkeypatch.setattr(prompt_memory, "mapped_tail_bytes", lambda: 0)

    def leave(guard: int) -> tuple[int, int]:
        """How many slots get their memory back, and what is available then."""
        pool = _pool_of_slots(slot, slots, lent)
        pool.memory_to_leave = cache.memory_beside_slots(guard)
        first = sum(array.missing_bytes(array.size) for array in pool._mapped_arrays)

        def available() -> int:
            return there - first + sum(a.missing_bytes(a.size) for a in pool._mapped_arrays)

        monkeypatch.setattr(cache, "_mem_available_bytes", available)
        _small_steps(pool, cache.MEMORY_BACK_STEPS)
        return pool.mapped_slots - (slots - lent), available()

    back, left = leave(guard)
    assert 29 <= back <= 30
    assert left - cache.SHORT_PROMPTS_KEEP - cache.COUNT_TAKES >= guard + cache.MEMORY_MARGIN
    # If one of them needs more, the slots leave it by themselves.
    if part == "guard":
        guard += 10 * slot
    else:
        monkeypatch.setattr(cache, part, getattr(cache, part) + 10 * slot)
    fewer, more_left = leave(guard)
    assert 9 <= back - fewer <= 11 and 9 * slot <= more_left - left <= 11 * slot


def test_the_slots_bring_other_cpus_lists_back_if_that_decides(monkeypatch):
    """One Spark after a prompt of nearly the full context, 2026-12-29: 10.17 GiB available,
    7.22 needed, 0.11 on the lists of other CPUs, and 563 slots stayed without memory."""
    pool = _pool_with_a_tail(1 << 30)
    pool._release_memory(1, 32816)
    room = pool.memory_to_leave + (1 << 30)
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
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: memory["others"])
    monkeypatch.setattr(cache, "empty_cpu_lists", empty)
    assert not _take_back(pool) and not emptied  # it would not be enough
    memory["others"] = 60 << 20
    assert _take_back(pool) and emptied == [60 << 20]
    assert pool._mapped_arrays[0].tail_mapped and pool.mapped_slots == pool.total_slots
    pool._release_memory(1, 32816)
    memory.update(shared=room, others=60 << 20)
    assert _take_back(pool) and len(emptied) == 1  # there was enough without them


def test_other_cpus_lists_come_back_for_some_of_the_slots_too(monkeypatch):
    slot, slots, lent = 15 << 20, 100, 40
    pool = _pool_of_slots(slot, slots, lent)
    memory = {"shared": pool.memory_to_leave + 20 * slot + (4 << 20), "others": 5 * slot}
    emptied, had = [], [slots - lent]

    def empty():
        emptied.append(memory["others"])
        memory["shared"] += memory["others"]
        memory["others"] = 0

    def available():  # each part leaves less for the next
        taken = pool._mapped_arrays[0].end // (pool._mapped_arrays[0].nbytes // slots) - had[0]
        return memory["shared"] - taken * slot

    monkeypatch.setattr(cache, "_mem_available_bytes", available)
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: memory["others"] if cpu is None else 0)
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: memory["others"])
    monkeypatch.setattr(cache, "empty_cpu_lists", empty)
    _small_steps(pool, cache.MEMORY_BACK_STEPS)
    back = pool.mapped_slots
    assert emptied == [5 * slot] and slots - lent + 24 <= back <= slots - lent + 25
    # Later: a look brings them back only if enough slots then fit.
    memory.update(shared=pool.memory_to_leave, others=(cache.MEMORY_BACK_MIN_SLOTS - 1) * slot)
    had[0] = back
    _small_steps(pool, 2 * cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == back and len(emptied) == 1
    memory["others"] = lent * slot
    _small_steps(pool, cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == slots and len(emptied) == 2


def test_short_lists_of_other_cpus_are_not_looked_for(monkeypatch):
    """One Spark, 2027-01-02: 0.35 GiB waited on the lists of 20 CPUs, none of them long. The slots
    without memory looked for it every 16 steps, 5 to 10 ms each time, and got nothing."""
    slot, slots, lent = 15 << 20, 100, 40
    pool = _pool_of_slots(slot, slots, lent)
    looked = []
    monkeypatch.setattr(cache, "_mem_available_bytes", lambda: pool.memory_to_leave)
    monkeypatch.setattr(cache, "cpu_list_bytes", lambda cpu=None: lent * slot if cpu is None else 0)
    monkeypatch.setattr(cache, "long_list_bytes", lambda but=None: 0)
    monkeypatch.setattr(cache, "empty_cpu_lists", lambda: looked.append(True))
    monkeypatch.setattr(prompt_memory, "mapped_tail_bytes", lambda: 0)
    _small_steps(pool, cache.MEMORY_BACK_STEPS + 3 * cache.MEMORY_BACK_RETRY_STEPS)
    assert pool.mapped_slots == slots - lent and not looked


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
