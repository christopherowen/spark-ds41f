# SPDX-License-Identifier: Apache-2.0
"""Free memory that waits on the CPUs' own lists.

Linux keeps a list of free pages for every CPU. What a thread frees in blocks of up to eight
pages goes to the list of the CPU it runs on, and the next allocation on that CPU takes it from
there. That is all memory of a process that ends, and with 64 KiB pages also what the driver
frees. A list holds up to an eighth of the memory divided by the number of CPUs (0.8 GiB on
GB10). What no one takes comes back at 6 MiB a second and CPU. Until then ``MemFree``,
``MemAvailable`` and CUDA's own number leave it out, and Linux may end a process for want of
memory before it empties the lists.

While the engine serves, one thread frees and takes the GPU memory, and it is kept on one CPU
(``worker.cpu_affinity``), so what it frees is there when it allocates next. During the start it
may run on many, and so do the compile processes: ``empty_cpu_lists`` is for them.
"""

import contextlib
import ctypes
import logging
import mmap
import os
import re
import time
from collections.abc import Iterable

logger = logging.getLogger(__name__)

LONG_LIST = 32 << 20  # a shorter list stays as it is
STEP = 64 << 20
MADV_POPULATE_WRITE = 23

_libc = ctypes.CDLL(None)
_LIST = re.compile(r"cpu: (\d+)\s+count:\s+(\d+)\s+high:\s+(\d+)")


def _read_lists() -> dict[int, tuple[int, int]]:
    """Of each CPU: the bytes on its list, and how many may stay there at present."""
    try:
        with open("/proc/zoneinfo") as zoneinfo:
            found = _LIST.findall(zoneinfo.read())
    except OSError:
        return {}
    page = os.sysconf("SC_PAGE_SIZE")
    lists: dict[int, tuple[int, int]] = {}
    for cpu, count, high in found:  # once for every memory zone
        on_list, may_stay = lists.get(int(cpu), (0, 0))
        lists[int(cpu)] = on_list + int(count) * page, may_stay + int(high) * page
    return lists


def cpu_list_bytes(cpu: int | None = None) -> int:
    """What waits on all lists, or on the list of ``cpu``."""
    lists = _read_lists()
    return sum(on_list for on, (on_list, _) in lists.items() if cpu is None or on == cpu)


def long_list_bytes(but: int | None = None) -> int:
    """What ``empty_cpu_lists`` can bring back: what waits on long lists, without that of the CPU
    ``but``. The short ones of 20 CPUs add up to 0.4 GiB, and they stay as they are."""
    lists = _read_lists()
    return sum(on_list for on, (on_list, _) in lists.items() if on != but and on_list >= LONG_LIST)


@contextlib.contextmanager
def on_one_cpu(cpu: int | None = None):
    """Keep this thread, and no other, on the CPU it is on, or on ``cpu``, and yield that CPU.

    Memory that is freed and taken again in here leaves the CPU's list as it was. The driver
    frees and allocates in the calling thread. A thread that starts in here would keep the one
    CPU: start none.
    """
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        yield None
        return
    allowed = os.sched_getaffinity(0)
    if not allowed:
        yield None
        return
    if cpu is None:
        cpu = _libc.sched_getcpu()
        if cpu not in allowed:
            cpu = min(allowed)
    os.sched_setaffinity(0, {cpu})
    try:
        yield cpu
    finally:
        os.sched_setaffinity(0, allowed)


def _host_memory(nbytes: int) -> object:
    memory = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    with contextlib.suppress(OSError):  # a kernel without huge pages
        memory.madvise(mmap.MADV_NOHUGEPAGE)  # they have lists of their own
    memory.madvise(MADV_POPULATE_WRITE)
    return memory


def _gpu_memory(nbytes: int) -> object:
    from spark_ds41.expert_slots.cache import _CudaDeviceArray

    return _CudaDeviceArray(nbytes - 1, 1)  # it asks for one more byte


def _take_list(cpu: int, held: list[object]) -> None:
    """Add to ``held`` memory from the list of ``cpu``, on which this thread runs.

    The list keeps the pages that processes use apart from those that the kernel and the driver
    use, and gives each only its own kind. So take one kind until the list no longer gets
    shorter, then the other.
    """
    import torch

    kinds = [_host_memory, _gpu_memory] if torch.cuda.is_initialized() else [_host_memory]
    for take in kinds:
        while (before := cpu_list_bytes(cpu)) >= LONG_LIST:
            nbytes = min(before, STEP) & -mmap.PAGESIZE
            held.append(take(nbytes))
            if before - cpu_list_bytes(cpu) < nbytes // 2:
                break


def empty_cpu_lists(cpus: Iterable[int] | None = None) -> int:
    """Give what waits on long lists back to the free memory that all CPUs share and that
    ``MemAvailable`` counts. Returns how much that was.

    For each long list the thread goes to that CPU, takes the memory from the list, and frees it
    on the CPU whose own list may keep the least, which passes it on. It needs at most twice
    ``STEP`` of other memory. For the start: while the engine serves, the memory that its one
    thread has freed is best left where that thread finds it. A process that shares no CPU with
    the engine may name its own ``cpus`` at any time: then only their lists are emptied. The CPU
    that passes the memory on may still be any, for a millisecond a step.
    """
    from spark_ds41.worker.cpu_affinity import get_container_cpuset

    started = time.perf_counter()
    lists = _read_lists()
    all_cpus = get_container_cpuset(record_env=False) & lists.keys()
    if len(all_cpus) < 2:
        return 0
    passes_on = min(all_cpus, key=lambda cpu: (lists[cpu][1], cpu))
    emptied = all_cpus if cpus is None else all_cpus & set(cpus)
    long = sorted(cpu for cpu in emptied - {passes_on} if lists[cpu][0] >= LONG_LIST)
    if not long:
        return 0
    allowed = os.sched_getaffinity(0)
    held: list[object] = []
    try:
        for cpu in long:
            os.sched_setaffinity(0, {cpu})
            _take_list(cpu, held)
            os.sched_setaffinity(0, {passes_on})
            held.clear()
    except (OSError, RuntimeError) as error:  # no memory to take, or a CPU not for us
        logger.warning("Memory stays on the lists of the CPUs: %s", error)
    finally:
        held.clear()
        os.sched_setaffinity(0, allowed)
    before = sum(on_list for on_list, _ in lists.values())
    moved = max(0, before - cpu_list_bytes())
    logger.info(
        "Free memory on the lists of %d CPUs is back in the shared free memory: %.2f GiB in %.0f ms",
        len(long), moved / (1 << 30), 1e3 * (time.perf_counter() - started),
    )
    return moved
