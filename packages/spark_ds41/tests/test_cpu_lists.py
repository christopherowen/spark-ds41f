"""Free memory on the CPUs' own lists: read it, and bring it back."""

import mmap
import os

import pytest
import torch

from spark_ds41 import cpu_lists
from spark_ds41.worker import cpu_affinity

MIB = 1 << 20
PAGE = 1 << 16
REFILL = 6 * MIB  # what a list takes at once from the shared memory when it runs empty


class Kernel:
    """Lists that hold process and driver pages apart, and a thread that moves between them."""

    def __init__(self, monkeypatch, lists, high=None, cpus=range(20)):
        self.lists = {cpu: {"host": 0, "gpu": 0, **lists.get(cpu, {})} for cpu in cpus}
        self.high = {cpu: 8 * MIB for cpu in cpus} | (high or {})
        self.shared = self.least_shared = 100_000 * MIB
        self.allowed = {5, 6, 7}
        self.visited = []
        self.fails_on = None
        monkeypatch.setattr(cpu_lists, "_read_lists", self.read)
        monkeypatch.setattr(cpu_lists, "_host_memory", lambda n: self.take("host", n))
        monkeypatch.setattr(cpu_lists, "_gpu_memory", lambda n: self.take("gpu", n))
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(cpu_affinity, "get_container_cpuset", lambda **kw: set(cpus))
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(self.allowed), raising=False)
        monkeypatch.setattr(os, "sched_setaffinity", self.move, raising=False)

    def read(self):
        return {c: (sum(kinds.values()), self.high[c]) for c, kinds in self.lists.items()}

    def move(self, pid, cpus):
        assert pid == 0  # this thread only
        self.allowed = set(cpus)
        self.visited.append(set(cpus))

    @property
    def cpu(self):
        (cpu,) = self.allowed
        return cpu

    def take(self, kind, nbytes):
        if self.fails_on == self.cpu:
            raise RuntimeError("no memory")
        return Block(self, kind, nbytes)


class Block:
    def __init__(self, kernel, kind, nbytes):
        self.kernel, self.kind, self.nbytes = kernel, kind, nbytes
        mine = kernel.lists[kernel.cpu]
        from_list = min(mine[kind], nbytes)
        mine[kind] -= from_list
        if from_list < nbytes:
            mine[kind] += REFILL
            kernel.shared -= nbytes - from_list + REFILL
            kernel.least_shared = min(kernel.least_shared, kernel.shared)

    def __del__(self):
        mine = self.kernel.lists[self.kernel.cpu]
        mine[self.kind] += self.nbytes
        too_many = max(0, sum(mine.values()) - self.kernel.high[self.kernel.cpu])
        mine[self.kind] -= too_many
        self.kernel.shared += too_many


def test_both_kinds_of_memory_come_back(monkeypatch):
    kernel = Kernel(
        monkeypatch,
        {6: {"host": 500 * MIB}, 8: {"gpu": 780 * MIB}, 9: {"host": 200 * MIB, "gpu": 300 * MIB}, 3: {"host": 20 * MIB}},
        high={cpu: 700 * MIB for cpu in range(1, 20)},  # all but one CPU would keep it
    )
    whole = kernel.shared + sum(on_list for on_list, _ in kernel.read().values())
    moved = cpu_lists.empty_cpu_lists()
    left = kernel.read()
    assert all(left[cpu][0] < cpu_lists.LONG_LIST for cpu in left)
    assert moved > 1700 * MIB and kernel.shared > whole - 80 * MIB
    assert kernel.shared + sum(on_list for on_list, _ in left.values()) == whole
    assert kernel.least_shared > 100_000 * MIB - 2 * cpu_lists.STEP - 2 * REFILL
    assert kernel.visited == [{6}, {0}, {8}, {0}, {9}, {0}, {5, 6, 7}]


def test_short_lists_are_left_alone(monkeypatch):
    kernel = Kernel(monkeypatch, {cpu: {"host": 31 * MIB} for cpu in range(20)})
    assert cpu_lists.empty_cpu_lists() == 0 and not kernel.visited


def test_only_the_cpu_that_passes_memory_on_keeps_a_list_if_all_are_long(monkeypatch):
    cpus = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]  # those of a one-Spark engine
    lists = {cpu: {"host": 300 * MIB} for cpu in cpus}
    kernel = Kernel(monkeypatch, lists, high={cpu: 300 * MIB for cpu in cpus} | {18: 90 * MIB}, cpus=cpus)
    assert cpu_lists.empty_cpu_lists() > 2800 * MIB
    assert {cpu for cpu in cpus if sum(kernel.lists[cpu].values()) >= cpu_lists.LONG_LIST} == {18}
    assert sum(kernel.lists[18].values()) == 90 * MIB


def test_a_process_may_empty_the_lists_of_its_own_cpus_only(monkeypatch):
    lists = {cpu: {"host": 300 * MIB} for cpu in (7, 8, 9)}
    kernel = Kernel(monkeypatch, lists, high={7: 700 * MIB, 8: 700 * MIB, 9: 700 * MIB})
    assert cpu_lists.empty_cpu_lists({8, 9}) > 500 * MIB
    assert max(sum(kernel.lists[cpu].values()) for cpu in (8, 9)) < cpu_lists.LONG_LIST
    assert sum(kernel.lists[7].values()) == 300 * MIB  # another process's
    assert kernel.visited == [{8}, {0}, {9}, {0}, {5, 6, 7}]  # the memory goes on through CPU 0


def test_one_cpu_alone_keeps_its_list(monkeypatch):
    kernel = Kernel(monkeypatch, {3: {"host": 300 * MIB}}, cpus=[3])
    assert cpu_lists.empty_cpu_lists() == 0 and not kernel.visited


def test_the_thread_keeps_its_cpus_if_there_is_no_memory_to_take(monkeypatch):
    kernel = Kernel(monkeypatch, {6: {"host": 100 * MIB}, 8: {"host": 100 * MIB}})
    kernel.fails_on = 8
    assert cpu_lists.empty_cpu_lists() > 90 * MIB
    assert kernel.allowed == {5, 6, 7} and kernel.lists[8]["host"] == 100 * MIB


def test_zones_of_one_cpu_add_up(monkeypatch, tmp_path):
    zone = "  pagesets\n" + "".join(
        f"    cpu: {cpu}\n              count:    {count}\n              high:     {high}\n"
        "              batch:    3\n              high_min: 134\n              high_max: 12606\n"
        for cpu, count, high in ((0, 10, 134), (1, 200, 900))
    )
    (tmp_path / "zoneinfo").write_text(f"Node 0, zone DMA\n{zone}Node 0, zone Normal\n{zone}")
    monkeypatch.setattr(os, "sysconf", lambda name: PAGE)
    monkeypatch.setattr(
        cpu_lists, "open", lambda path: (tmp_path / "zoneinfo").open(), raising=False
    )
    assert cpu_lists._read_lists() == {0: (20 * PAGE, 268 * PAGE), 1: (400 * PAGE, 1800 * PAGE)}
    assert cpu_lists.cpu_list_bytes(1) == 400 * PAGE and cpu_lists.cpu_list_bytes() == 420 * PAGE


def test_only_long_lists_can_come_back(monkeypatch):
    lists = {cpu: (18 * MIB, 400 * MIB) for cpu in range(20)} | {3: (90 * MIB, 400 * MIB), 7: (50 * MIB, 400 * MIB)}
    monkeypatch.setattr(cpu_lists, "_read_lists", lambda: lists)
    assert cpu_lists.long_list_bytes() == 140 * MIB and cpu_lists.long_list_bytes(but=3) == 50 * MIB


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="needs Linux")
@pytest.mark.parametrize("kind", ["host", "gpu"])
def test_memory_freed_on_another_cpu_counts_as_available_again(kind):
    """On the real kernel. With 4 KiB pages the driver's memory never waits on a list."""
    if kind == "gpu":
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        torch.cuda.init()
    take = cpu_lists._host_memory if kind == "host" else cpu_lists._gpu_memory
    allowed = os.sched_getaffinity(0)
    cpu = max(allowed)
    before = cpu_lists.cpu_list_bytes(cpu)
    try:
        os.sched_setaffinity(0, {cpu})
        held = [take(cpu_lists.STEP) for _ in range(12)]
        held.clear()
    finally:
        os.sched_setaffinity(0, allowed)
    waits = cpu_lists.cpu_list_bytes(cpu)
    if waits - before < 200 * MIB:
        assert kind == "gpu" and mmap.PAGESIZE == 4096
        pytest.skip("this kernel gives it back at once")
    everywhere = cpu_lists.cpu_list_bytes()
    moved = cpu_lists.empty_cpu_lists()
    print(f"{kind}: {waits >> 20} MiB on the list of CPU {cpu}, then {cpu_lists.cpu_list_bytes(cpu) >> 20}")
    assert cpu_lists.cpu_list_bytes(cpu) < 64 * MIB
    assert moved > (waits - before) * 0.8 and cpu_lists.cpu_list_bytes() < everywhere - moved * 0.8
    assert os.sched_getaffinity(0) == allowed
