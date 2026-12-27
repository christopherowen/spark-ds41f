# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the b12x project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``--load-format direct``: safetensors weights read with O_DIRECT through a registered
host ring and copied straight into the model's CUDA parameters.

The loader is for unified-memory GPUs such as GB10, where the GPU reads pageable
memory through the host page tables. There a load through the page cache costs twice:

- every byte read stays in the page cache, which counts as available memory but takes
  the free memory the CUDA allocator needs for the KV cache and graphs allocated after
  loading;
- a copy from a memory-mapped checkpoint page the process has not touched can hang
  (driver R580, 64 KiB pages); ``weight_transfer.copy_weight`` copies such sources into
  anonymous memory first.

So nothing here maps the checkpoint or reads it through the page cache:

- The weights iterator yields meta tensors that carry each tensor's checkpoint range
  (``direct_io.DirectWeightSession``). Model weight loaders route them into parameter
  views as usual, and ``weight_transfer`` hands each copy to the session, which
  records it and later reads it with O_DIRECT through a 16 MiB registered ring into
  its destination. Scalars and the model's declared metadata are read into CPU
  tensors, and copies the session declines go to Torch.
- Tensors the model reads from the checkpoint files while serving
  (``checkpoint_file_weight_filter``, such as DeepSeek-V4.1's Engram tables) never pass
  through the reader: the iterator yields vLLM's file-source descriptors for them
  (``weight_utils.file_source_tensor``), in name order with the file's other tensors.

The device must report pageable memory access through the host page tables; the
loader refuses others, since it has no GPU-direct-storage path. The native helper
(``direct_io/_native.py``) is built on first use. ``model_loader_extra_config`` takes
``io_threads``, the reads in flight (1-16, default 8). The loader logs one summary line
once the weights are loaded.
"""

from contextlib import contextmanager
import dataclasses
import gc
import heapq
import json
import logging
import math
import os
import re
import time
import weakref
from pathlib import Path

import torch
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from vllm.logger import init_logger
from spark_ds41.worker.mem_utils import reclaim_uma_memory, trim_host_heap
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from spark_ds41.direct_io import (
    DirectWeightSession,
    capabilities,
)
from vllm.model_executor.model_loader.ep_weight_filter import should_skip_weight
from spark_ds41.direct_io.weight_transfer import weight_transfer
from spark_ds41.worker import display_carveout

logger = init_logger(__name__)

_ARENA_ALIGN_BYTES = 256
_PRESERVE_STORAGE_MAX_BYTES = 1 << 20
_TOUCH_STRIDE_BYTES = 1 << 21
_SPONGE_CHUNK_BYTES = 1 << 27
_SPONGE_MIN_CHUNK_BYTES = 1 << 21
_SPONGE_HEADROOM_BYTES = 12 << 30
_SPONGE_POST_LOAD_HEADROOM_BYTES = 16 << 30
_SPONGE_POST_LOAD_MIN_HIGH_BYTES = 256 << 20
_SPONGE_MIN_MODEL_BYTES = 256 << 20
_SPONGE_POST_LOAD_SCRATCH_BYTES = 512 << 20
_SPONGE_RESERVE_HIGH_MAX_BYTES = 512 << 20
_NVIDIA_MIN_SYS_ALLOC_BYTES = 65536
_GPU_HUGEPAGE_BYTES = 1 << 21
_HIGH_ORDER_SPONGE_TARGETS_64K = tuple(65536 << order for order in range(13, 5, -1))
# Consecutive MoE layers whose dense weights lie in front of their experts.
_LAYERS_PER_BLOCK = 5
_LAYER_PREFIX = re.compile(r".*?\blayers\.\d+(?=\.)")
_HELD_SPONGE_STACK: list[list[torch.nn.Module]] = []
_HELD_TAIL_MASK_STACK: list[list[torch.Tensor]] = []
# Models whose ``_direct_buddy_sponge`` was kept after their weights loaded.
_SPONGE_HOLDERS: weakref.WeakSet[torch.nn.Module] = weakref.WeakSet()
_PREALLOCATED_CUDA_POOL_BYTES: int = 0
_PREALLOCATED_CUDA_POOL_FRONT_CLEAN: bool = True
_PREALLOCATED_CUDA_POOL_RANGE: tuple[int, int] = (0, 0)
_PREALLOCATED_CUDA_POOL_GUARDED: bool = False
_PREALLOCATED_CUDA_POOL_RESIZE_CB = None
_PREALLOCATED_CUDA_POOL_RELEASE_CB = None
_DEFER_ARENA_WEIGHT_ALLOC: int = 0


def is_deferring_arena_weight_alloc() -> bool:
    """True while ``DirectModelLoader.create_model`` defers large uninitialized
    parameter allocations to ``meta`` so ``bind_weight_arena`` allocates them
    once under the buddy sponge instead of allocating and freeing them twice."""
    return _DEFER_ARENA_WEIGHT_ALLOC > 0


@contextmanager
def defer_arena_weight_alloc():
    global _DEFER_ARENA_WEIGHT_ALLOC
    _DEFER_ARENA_WEIGHT_ALLOC += 1
    try:
        yield
    finally:
        _DEFER_ARENA_WEIGHT_ALLOC -= 1


def set_preallocated_cuda_pool_bytes(
    num_bytes: int,
    *,
    front_clean: bool = True,
    pool_range: tuple[int, int] = (0, 0),
    resize_cb=None,
    release_cb=None,
) -> None:
    """Record whether Worker.init_device pre-allocated a single contiguous CUDA
    caching-allocator segment so bind_weight_arena skips redundant buddy soaking,
    (when resize_cb is provided) sizes the permanent pool to the model, and
    (when release_cb is provided) releases the pool atomically on fallback."""
    global _PREALLOCATED_CUDA_POOL_BYTES
    global _PREALLOCATED_CUDA_POOL_FRONT_CLEAN
    global _PREALLOCATED_CUDA_POOL_RANGE
    global _PREALLOCATED_CUDA_POOL_GUARDED
    global _PREALLOCATED_CUDA_POOL_RESIZE_CB
    global _PREALLOCATED_CUDA_POOL_RELEASE_CB
    clamped = max(0, int(num_bytes))
    _PREALLOCATED_CUDA_POOL_BYTES = clamped
    _PREALLOCATED_CUDA_POOL_FRONT_CLEAN = bool(front_clean)
    _PREALLOCATED_CUDA_POOL_RANGE = (
        (int(pool_range[0]), int(pool_range[1])) if clamped > 0 else (0, 0)
    )
    _PREALLOCATED_CUDA_POOL_GUARDED = False
    _PREALLOCATED_CUDA_POOL_RESIZE_CB = resize_cb
    _PREALLOCATED_CUDA_POOL_RELEASE_CB = release_cb


def _alloc_in_pool_range(
    nbytes: int,
    device: torch.device,
    pool_range: tuple[int, int],
) -> torch.Tensor | None:
    """Allocate a ``uint8`` slice strictly inside ``[pool_ptr, pool_end)``.

    If the caching allocator ever satisfied the request from a newly created
    segment outside ``pool_range``, free and return ``None`` immediately so
    in-pool tier guards never trigger an extra ``cudaMalloc``.
    """
    pool_ptr, pool_end = pool_range
    if nbytes <= 0 or pool_ptr <= 0 or pool_end <= pool_ptr:
        return None
    try:
        buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
    except torch.OutOfMemoryError:
        return None
    ptr = int(buf.data_ptr()) if hasattr(buf, "data_ptr") else 0
    if not (pool_ptr <= ptr < pool_end):
        del buf
        torch.accelerator.empty_cache()
        return None
    return buf


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def parse_buddyinfo_order13(
    text: str, page_bytes: int | None = None
) -> tuple[int, int]:
    """Return ``(sub_order13_bytes, order13_plus_bytes)`` from ``/proc/buddyinfo``.

    On 64 KiB-page kernels (such as GB10), buddy order 13 is a 512 MiB contiguous
    block. Returns ``(0, 0)`` when ``page_bytes`` is not 64 KiB.
    """
    if page_bytes is None:
        try:
            page_bytes = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            return 0, 0
    if page_bytes != 65536:
        return 0, 0
    sub_order13 = 0
    order13_plus = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) <= 4 or parts[0] != "Node" or parts[2] != "zone":
            continue
        for order, raw in enumerate(parts[4:]):
            try:
                count = int(raw)
            except ValueError:
                continue
            block_bytes = count * (page_bytes << order)
            if order < 13:
                sub_order13 += block_bytes
            else:
                order13_plus += block_bytes
    return sub_order13, order13_plus


def parse_buddyinfo_blocks(
    text: str, page_bytes: int | None = None
) -> dict[int, int]:
    """Return ``{block_size_bytes: total_free_bytes}`` across all zones in
    ``/proc/buddyinfo`` for any base OS page size (both 4 KiB and 64 KiB)."""
    if page_bytes is None:
        try:
            page_bytes = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            return {}
    if page_bytes <= 0:
        return {}
    blocks: dict[int, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) <= 4 or parts[0] != "Node" or parts[2] != "zone":
            continue
        for order, raw in enumerate(parts[4:]):
            try:
                count = int(raw)
            except ValueError:
                continue
            if count <= 0:
                continue
            bsz = page_bytes << order
            blocks[bsz] = blocks.get(bsz, 0) + count * bsz
    return blocks


def select_buddy_sponge_target(
    text: str,
    *,
    required_bytes: int,
    page_bytes: int | None = None,
    min_alloc_bytes: int = _NVIDIA_MIN_SYS_ALLOC_BYTES,
) -> tuple[int, int, int]:
    """Choose ``(target_block_bytes, sub_target_bytes, at_or_above_target_bytes)``.

    ``nvidia.ko`` (`nv_alloc_system_pages`) satisfies `cuMemCreate` allocations on
    UMA by draining smaller buddy orders from ``64 KiB`` upward before splitting
    higher-order physical blocks. Low-order physical fragments self-conflict across
    GB10's physically-indexed 24 MiB L2 slices and DRAM banks.

    1. On 64 KiB kernels, walk descending high-order targets from ``512 MiB``
       (Order 13) down to ``4 MiB`` (Order 6) and choose the largest target whose
       cumulative free bytes at or above that order cover
       ``max(required_bytes, _SPONGE_CHUNK_BYTES)``.
    2. Otherwise, pick the highest block size in ``(2 MiB, 1 MiB, 512 KiB)`` whose
       cumulative free bytes at or above that order cover ``min(required_bytes, 512 MiB)``,
       counting only ``>= 64 KiB`` blocks in ``sub_target_bytes`` (the orders ``nvidia.ko``
       consumes ahead of the target).
    """
    blocks = parse_buddyinfo_blocks(text, page_bytes=page_bytes)
    if not blocks:
        return 0, 0, 0

    eff_page_bytes = page_bytes
    if eff_page_bytes is None:
        try:
            eff_page_bytes = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            eff_page_bytes = 0

    if eff_page_bytes == 65536:
        full_cover = max(required_bytes, _SPONGE_CHUNK_BYTES)
        for target_bsz in _HIGH_ORDER_SPONGE_TARGETS_64K:
            high_bytes = sum(tot for bsz, tot in blocks.items() if bsz >= target_bsz)
            sub_bytes = sum(
                tot for bsz, tot in blocks.items() if min_alloc_bytes <= bsz < target_bsz
            )
            if high_bytes >= full_cover and sub_bytes > 0:
                return target_bsz, sub_bytes, high_bytes

    min_high_needed = min(max(required_bytes // 4, _GPU_HUGEPAGE_BYTES), 512 << 20)
    for target_bsz in (_GPU_HUGEPAGE_BYTES, 1 << 20, 512 << 10):
        high_bytes = sum(tot for bsz, tot in blocks.items() if bsz >= target_bsz)
        sub_bytes = sum(
            tot for bsz, tot in blocks.items() if min_alloc_bytes <= bsz < target_bsz
        )
        if high_bytes >= min_high_needed and sub_bytes > 0:
            return target_bsz, sub_bytes, high_bytes
    return 0, 0, 0


def _available_uma_or_gpu_bytes(
    device: torch.device,
    *,
    meminfo_path: Path | None = Path("/proc/meminfo"),
) -> int:
    """Return usable free bytes before KV allocation.

    On integrated UMA GPUs (GB10), ``cudaMemGetInfo`` reports ``MemFree`` and omits
    reclaimable clean VFS page cache, underreporting usable memory by tens of GiB
    compared to ``/proc/meminfo`` ``MemAvailable`` (the metric vLLM's ``MemorySnapshot``
    and ``memguard`` enforce).
    """
    gpu_free = 0
    try:
        gpu_free, _ = torch.accelerator.get_memory_info(device)
    except Exception:  # noqa: BLE001
        gpu_free = 0
    if meminfo_path is not None:
        try:
            if capabilities(device.index or 0).get("integrated", 0):
                for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        avail_kib = int(line.split()[1])
                        return avail_kib * 1024
        except Exception:  # noqa: BLE001
            pass
    return gpu_free


def _try_thp_buddy_defrag(
    deficit_bytes: int,
    *,
    avail_bytes: int,
    headroom_bytes: int = _SPONGE_HEADROOM_BYTES,
) -> None:
    # Best-effort unprivileged buddy compaction via MADV_HUGEPAGE page faults
    # when transparent_hugepage/defrag is set to madvise on 4 KiB kernels.
    import ctypes
    import mmap

    if deficit_bytes < _GPU_HUGEPAGE_BYTES:
        return
    try:
        page_sz = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return
    if page_sz != 4096:
        return
    max_safe = avail_bytes - headroom_bytes - (2 << 30)
    span = min(deficit_bytes, max_safe, 32 << 30)
    span = (span // _GPU_HUGEPAGE_BYTES) * _GPU_HUGEPAGE_BYTES
    if span < _GPU_HUGEPAGE_BYTES:
        return
    mm = None
    try:
        libc = ctypes.CDLL("libc.so.6")
        mm = mmap.mmap(
            -1,
            span + _GPU_HUGEPAGE_BYTES,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        aligned = _align_up(base, _GPU_HUGEPAGE_BYTES)
        if (
            libc.madvise(
                ctypes.c_void_p(aligned),
                ctypes.c_size_t(span),
                ctypes.c_int(14),  # MADV_HUGEPAGE on Linux
            )
            == 0
        ):
            mv = memoryview(mm)[aligned - base : aligned - base + span]
            mv[::_GPU_HUGEPAGE_BYTES] = b"\x01" * (span // _GPU_HUGEPAGE_BYTES)
            del mv
    except Exception:  # noqa: BLE001
        pass
    finally:
        if mm is not None:
            try:
                mm.close()
            except Exception:  # noqa: BLE001
                pass


def _allocate_order13_sponge(
    device: torch.device,
    *,
    required_bytes: int,
    buddyinfo_path: Path = Path("/proc/buddyinfo"),
    meminfo_path: Path | None = Path("/proc/meminfo"),
    page_bytes: int | None = None,
    headroom_bytes: int = _SPONGE_HEADROOM_BYTES,
    chunk_bytes: int = _SPONGE_CHUNK_BYTES,
) -> list[torch.Tensor]:
    """Temporarily soak fragmented sub-hugepage buddy blocks (``64 KiB .. 1 MiB``,
    or ``< 512 MiB`` when Order-13 blocks exist) so subsequent model weight and
    post-load allocations draw from ``>= 1-2 MiB`` (or ``512 MiB``) contiguous
    physical blocks without exhausting ``>= 64 KiB`` buddy pools into order-4
    page-cache slowpath reclaim."""
    try:
        text = buddyinfo_path.read_text(encoding="utf-8")
    except OSError:
        return []
    target_bsz, sub_target_bytes, high_target_bytes = select_buddy_sponge_target(
        text, required_bytes=required_bytes, page_bytes=page_bytes
    )
    if target_bsz == 0:
        return []
    eff_chunk = min(chunk_bytes, max(_SPONGE_MIN_CHUNK_BYTES, sub_target_bytes))
    eff_chunk = max(
        _SPONGE_MIN_CHUNK_BYTES,
        (eff_chunk // _SPONGE_MIN_CHUNK_BYTES) * _SPONGE_MIN_CHUNK_BYTES,
    )
    if sub_target_bytes < eff_chunk or high_target_bytes < _SPONGE_MIN_CHUNK_BYTES:
        return []
    avail_bytes = _available_uma_or_gpu_bytes(device, meminfo_path=meminfo_path)
    if buddyinfo_path == Path("/proc/buddyinfo") and meminfo_path == Path("/proc/meminfo"):
        avail_bytes = max(0, avail_bytes - _pending_offload_pool_bytes())
    if avail_bytes <= 0:
        return []
    if (
        buddyinfo_path == Path("/proc/buddyinfo")
        and target_bsz == _GPU_HUGEPAGE_BYTES
        and high_target_bytes < required_bytes
    ):
        _try_thp_buddy_defrag(
            required_bytes - high_target_bytes,
            avail_bytes=avail_bytes,
            headroom_bytes=headroom_bytes,
        )
        try:
            text = buddyinfo_path.read_text(encoding="utf-8")
            target_bsz, sub_target_bytes, high_target_bytes = (
                select_buddy_sponge_target(
                    text, required_bytes=required_bytes, page_bytes=page_bytes
                )
            )
            if target_bsz == 0 or sub_target_bytes < eff_chunk:
                return []
        except OSError:
            pass
    # Cap soak so (sub + high) keeps >= required_bytes + reserve_high in >=64K buddy
    # lists, preventing __alloc_pages_slowpath(order=4) 64 KiB fallback when
    # high_target_bytes < required_bytes while still draining all 64K..512K blocks.
    soak_goal = sub_target_bytes + (
        eff_chunk if target_bsz <= _GPU_HUGEPAGE_BYTES else 0
    )
    eff_page_bytes = page_bytes
    if eff_page_bytes is None:
        try:
            eff_page_bytes = os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            eff_page_bytes = 0
    # 4 KiB kernels spend ~2% (~20 MiB/GiB) of additional non-reclaimable RAM on
    # CPU/GPU PTEs and UVM metadata across sponge + weight mappings.
    usable_after_headroom = avail_bytes - headroom_bytes
    if eff_page_bytes == 4096 and headroom_bytes > 0 and usable_after_headroom > 0:
        usable_after_headroom = (usable_after_headroom * 48) // 49
    reserve_high = min(_SPONGE_RESERVE_HIGH_MAX_BYTES, high_target_bytes // 4)
    buddy_cap = (sub_target_bytes + high_target_bytes) - required_bytes - reserve_high
    mem_cap = usable_after_headroom - required_bytes
    budget = min(soak_goal, buddy_cap, mem_cap)
    num_chunks = int(budget // eff_chunk)
    if num_chunks <= 0:
        return []
    live_buddy = buddyinfo_path == Path("/proc/buddyinfo")
    t0 = time.monotonic()
    sponge: list[torch.Tensor] = []
    try:
        for idx in range(num_chunks):
            chunk = torch.empty((eff_chunk,), dtype=torch.uint8, device=device)
            if eff_chunk >= _TOUCH_STRIDE_BYTES:
                chunk[::_TOUCH_STRIDE_BYTES].zero_()
            elif eff_chunk > 0:
                chunk[:1].zero_()
            sponge.append(chunk)
            if live_buddy and target_bsz < (65536 << 13):
                # Linux serves nvidia.ko GFP_KERNEL (__GFP_COMP) allocations from
                # MIGRATE_UNMOVABLE sub-target lists first, then >= target_bsz
                # Unmovable blocks BEFORE stealing Movable sub-target lists.
                # Stop the instant >= target_bsz free bytes drop by one chunk so we
                # never waste >= 2 MiB blocks inside the sponge!
                if idx == 0 or (idx + 1) % 2 == 0:
                    torch.accelerator.synchronize(device)
                    try:
                        cur_blocks = parse_buddyinfo_blocks(
                            buddyinfo_path.read_text(encoding="utf-8"),
                            page_bytes=page_bytes,
                        )
                        cur_high = sum(
                            tot for bsz, tot in cur_blocks.items() if bsz >= target_bsz
                        )
                        if high_target_bytes - cur_high >= eff_chunk:
                            # Pop the single chunk that crossed into >= target_bsz so
                            # even that block returns to the high-order pool.
                            sponge.pop()
                            torch.accelerator.empty_cache()
                            high_target_bytes = cur_high + eff_chunk
                            break
                    except OSError:
                        pass
        if sponge:
            torch.accelerator.synchronize(device)
            logger.info(
                "Buddy hugepage sponge soaked %.1f MiB (%d chunks) in %.2f s so %.1f MiB "
                "of weights draw >= %.1f MiB contiguous physical blocks (%.1f MiB available)",
                (len(sponge) * eff_chunk) / (1 << 20),
                len(sponge),
                time.monotonic() - t0,
                required_bytes / (1 << 20),
                target_bsz / (1 << 20),
                high_target_bytes / (1 << 20),
            )
    except torch.OutOfMemoryError:
        pass
    return sponge


def _trim_sponge_for_post_load(
    sponge: list[torch.Tensor],
    device: torch.device,
    *,
    target_bsz: int,
    buddyinfo_path: Path = Path("/proc/buddyinfo"),
    meminfo_path: Path | None = Path("/proc/meminfo"),
    page_bytes: int | None = None,
    post_load_headroom_bytes: int = _SPONGE_POST_LOAD_HEADROOM_BYTES,
    min_high_bytes: int = _SPONGE_POST_LOAD_MIN_HIGH_BYTES,
) -> list[torch.Tensor]:
    """Release or trim the sponge after arena + MoE allocation when either no
    ``>= target_bsz`` blocks remain to protect or ``MemAvailable`` would fall
    below ``post_load_headroom_bytes`` during ``load_weights`` / post-load."""
    if not sponge:
        return sponge
    chunk_bytes = sponge[0].numel() * sponge[0].element_size()
    initial_mib = (len(sponge) * chunk_bytes) / (1 << 20)
    if target_bsz > 0:
        try:
            cur_blocks = parse_buddyinfo_blocks(
                buddyinfo_path.read_text(encoding="utf-8"),
                page_bytes=page_bytes,
            )
            cur_high = sum(
                tot for bsz, tot in cur_blocks.items() if bsz >= target_bsz
            )
            if cur_high < min_high_bytes:
                logger.info(
                    "Releasing %.1f MiB buddy sponge before weight load "
                    "(%.1f MiB of >= %.1f MiB blocks remain; weights already "
                    "claimed the high-order pool)",
                    initial_mib,
                    cur_high / (1 << 20),
                    target_bsz / (1 << 20),
                )
                sponge.clear()
                torch.accelerator.empty_cache()
                return sponge
        except OSError:
            pass
    avail_after = _available_uma_or_gpu_bytes(device, meminfo_path=meminfo_path)
    if 0 < avail_after < post_load_headroom_bytes and chunk_bytes > 0:
        deficit = post_load_headroom_bytes - avail_after
        drop_chunks = min(len(sponge), (deficit + chunk_bytes - 1) // chunk_bytes)
        if drop_chunks >= len(sponge):
            logger.info(
                "Releasing %.1f MiB buddy sponge before weight load to preserve "
                "%.1f MiB post-load MemAvailable headroom (%.1f MiB available)",
                initial_mib,
                post_load_headroom_bytes / (1 << 20),
                avail_after / (1 << 20),
            )
            sponge.clear()
        elif drop_chunks > 0:
            del sponge[-drop_chunks:]
            logger.info(
                "Trimmed buddy sponge by %.1f MiB (retaining %.1f MiB) to preserve "
                "%.1f MiB post-load MemAvailable headroom",
                (drop_chunks * chunk_bytes) / (1 << 20),
                (len(sponge) * chunk_bytes) / (1 << 20),
                post_load_headroom_bytes / (1 << 20),
            )
        torch.accelerator.empty_cache()
    return sponge


def _pending_offload_pool_bytes() -> int:
    """Return host-pinned bytes reserved for an unallocated ``GlobalExpertSlotPool``."""
    try:
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

        pool = GlobalExpertSlotPool.get_active_pool()
        if pool is not None and not getattr(pool, "_allocated", True):
            return int(pool.estimated_allocation_bytes())
    except Exception:  # noqa: BLE001
        pass
    return 0


def _is_expert_offload_active() -> bool:
    from spark_ds41.cluster_features import get_expert_offload_config

    if get_expert_offload_config().enabled:
        return True
    try:
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool

        return GlobalExpertSlotPool.get_active_pool() is not None
    except Exception:  # noqa: BLE001
        return False


def held_sponge_bytes() -> int:
    """Memory in retained sponges, free again once the target and drafter are loaded."""
    return sum(
        chunk.numel() * chunk.element_size()
        for model in _SPONGE_HOLDERS
        for chunk in getattr(model, "_direct_buddy_sponge", None) or ()
    )


def release_held_buddy_sponges(device: torch.device | None = None) -> None:
    """Release any retained ``_direct_buddy_sponge`` across active hold scopes
    before large deferred host-pinned allocations (e.g. ``GlobalExpertSlotPool``),
    preserving ``_direct_hot_tier_guard`` for subsequent drafter/workspace placement."""
    if not _HELD_SPONGE_STACK:
        return
    had_sponge = False
    for frame in _HELD_SPONGE_STACK:
        for model in list(frame):
            sponge = getattr(model, "_direct_buddy_sponge", None)
            if hasattr(model, "_direct_buddy_sponge"):
                delattr(model, "_direct_buddy_sponge")
            if hasattr(model, "_direct_buddy_sponge_target_bsz"):
                delattr(model, "_direct_buddy_sponge_target_bsz")
            if sponge:
                had_sponge = True
                sponge.clear()
    if had_sponge:
        reclaim_uma_memory(
            device,
            synchronize=device is not None and device.type == "cuda",
        )


def release_weight_arena_sponge(
    model: torch.nn.Module,
    device: torch.device | None = None,
) -> None:
    """Release a retained ``model._direct_buddy_sponge`` and any hot-tier guard
    after post-load processing."""
    sponge = getattr(model, "_direct_buddy_sponge", None)
    if hasattr(model, "_direct_buddy_sponge"):
        delattr(model, "_direct_buddy_sponge")
    if hasattr(model, "_direct_buddy_sponge_target_bsz"):
        delattr(model, "_direct_buddy_sponge_target_bsz")
    if hasattr(model, "_direct_hot_tier_guard"):
        delattr(model, "_direct_hot_tier_guard")
    had_sponge = bool(sponge)
    if sponge:
        sponge.clear()
    reclaim_uma_memory(device, synchronize=had_sponge and device is not None and device.type == "cuda")


def defer_weight_arena_sponge_release(model: torch.nn.Module) -> bool:
    """Defer releasing ``model._direct_buddy_sponge`` or ``_direct_hot_tier_guard``
    when a ``hold_weight_arena_sponge`` scope is active (for example, to keep the
    target's sponge / hot-tier Order-13 reservation pinned until a speculative
    drafter begins loading)."""
    if not _HELD_SPONGE_STACK or not (
        hasattr(model, "_direct_buddy_sponge")
        or hasattr(model, "_direct_hot_tier_guard")
        or hasattr(model, "_direct_pool_front_guard")
    ):
        return False
    held = _HELD_SPONGE_STACK[-1]
    if model not in held:
        held.append(model)
    return True


def _mask_pool_tail_before_hot_tier_release(
    device: torch.device,
    pool_range: tuple[int, int],
) -> list[torch.Tensor]:
    """Temporarily mask all ``>= 2 MiB`` cached-free ``large_pool`` holes inside
    ``pool_range`` before releasing ``_direct_hot_tier_guard`` so PyTorch's
    size-ordered best-fit ``lower_bound`` cannot route drafter weights into any
    smaller low-order tail hole."""
    pool_ptr, pool_end = pool_range
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or pool_ptr <= 0
        or pool_end <= pool_ptr
    ):
        return []
    masks: list[torch.Tensor] = []
    for shift in range(30, 20, -1):  # 1 GiB down to 2 MiB (large_pool floor)
        chunk_bytes = 1 << shift
        while len(masks) < 128:
            cached_free = max(
                0,
                int(torch.cuda.memory_reserved(device))
                - int(torch.cuda.memory_allocated(device)),
            )
            if cached_free < chunk_bytes:
                break
            buf = _alloc_in_pool_range(chunk_bytes, device, pool_range)
            if buf is None:
                break
            masks.append(buf)
    return masks


def trim_held_weight_arena_sponges(
    device: torch.device,
    *,
    buddyinfo_path: Path = Path("/proc/buddyinfo"),
    meminfo_path: Path | None = Path("/proc/meminfo"),
    page_bytes: int | None = None,
    post_load_headroom_bytes: int = _SPONGE_POST_LOAD_HEADROOM_BYTES,
) -> None:
    """Trim or release any sponges held in the active ``hold_weight_arena_sponge``
    scope so ``MemAvailable`` stays at or above ``post_load_headroom_bytes`` and
    open any reserved Order-13 hot-tier window right before a subsequent model
    (such as a speculative drafter) allocates weights."""
    if not _HELD_SPONGE_STACK:
        return
    for model in list(_HELD_SPONGE_STACK[-1]):
        if hasattr(model, "_direct_hot_tier_guard"):
            if _HELD_TAIL_MASK_STACK:
                _HELD_TAIL_MASK_STACK[-1].extend(
                    _mask_pool_tail_before_hot_tier_release(
                        device, _PREALLOCATED_CUDA_POOL_RANGE
                    )
                )
            delattr(model, "_direct_hot_tier_guard")
        sponge = getattr(model, "_direct_buddy_sponge", None)
        if not sponge:
            continue
        target_bsz = int(getattr(model, "_direct_buddy_sponge_target_bsz", 0))
        remaining = _trim_sponge_for_post_load(
            sponge,
            device,
            target_bsz=target_bsz,
            buddyinfo_path=buddyinfo_path,
            meminfo_path=meminfo_path,
            page_bytes=page_bytes,
            post_load_headroom_bytes=post_load_headroom_bytes,
        )
        if not remaining:
            if hasattr(model, "_direct_buddy_sponge"):
                delattr(model, "_direct_buddy_sponge")
            if hasattr(model, "_direct_buddy_sponge_target_bsz"):
                delattr(model, "_direct_buddy_sponge_target_bsz")


@contextmanager
def hold_weight_arena_sponge(device: torch.device | None = None):
    """Hold retained buddy sponges across sequential model loads (target + drafter)
    and release them together on exit."""
    held: list[torch.nn.Module] = []
    tail_masks: list[torch.Tensor] = []
    _HELD_SPONGE_STACK.append(held)
    _HELD_TAIL_MASK_STACK.append(tail_masks)
    try:
        yield held
    finally:
        _HELD_TAIL_MASK_STACK.pop()
        tail_masks.clear()
        _HELD_SPONGE_STACK.pop()
        release_front_guard = _is_expert_offload_active()
        had_sponge = False
        for model in held:
            if hasattr(model, "_direct_hot_tier_guard"):
                delattr(model, "_direct_hot_tier_guard")
            if release_front_guard and hasattr(model, "_direct_pool_front_guard"):
                delattr(model, "_direct_pool_front_guard")
            sponge = getattr(model, "_direct_buddy_sponge", None)
            if hasattr(model, "_direct_buddy_sponge"):
                delattr(model, "_direct_buddy_sponge")
            if hasattr(model, "_direct_buddy_sponge_target_bsz"):
                delattr(model, "_direct_buddy_sponge_target_bsz")
            if sponge:
                had_sponge = True
                sponge.clear()
        if had_sponge:
            reclaim_uma_memory(
                device,
                synchronize=device is not None and device.type == "cuda",
            )


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def _refresh_module_weight_views(model: torch.nn.Module) -> None:
    """Rebind cached tensor slice views (e.g. ``shard_weight``) after ``param.set_``."""
    for module in model.modules():
        refresh = getattr(module, "_refresh_views", None)
        if callable(refresh):
            refresh()


def _layer_prefix(name: str) -> str | None:
    """``model.layers.7`` for a parameter of that layer, None outside the layers."""
    match = _LAYER_PREFIX.match(name)
    return match.group(0) if match else None


def _split_into_layer_blocks(
    arena_groups: dict[int, tuple],
    moe_groups: dict[int, tuple],
    layer_of: dict[int, str | None],
    layers_per_block: int = _LAYERS_PER_BLOCK,
) -> tuple[tuple[dict, dict], list[tuple[dict, dict]]]:
    """Return ``(rest, blocks)``, each a pair of dense and MoE groups. A block holds
    ``layers_per_block`` consecutive MoE layers, ``rest`` what belongs to none."""
    layers = dict.fromkeys(layer_of.get(ptr) for ptr in moe_groups)
    layers.pop(None, None)
    block_of = {layer: i // layers_per_block for i, layer in enumerate(layers)}
    rest: tuple[dict, dict] = ({}, {})
    blocks: list[tuple[dict, dict]] = [
        ({}, {}) for _ in range(math.ceil(len(layers) / layers_per_block))
    ]
    for kind, groups in enumerate((arena_groups, moe_groups)):
        for ptr, group in groups.items():
            block = block_of.get(layer_of.get(ptr))
            (rest if block is None else blocks[block])[kind][ptr] = group
    return rest, blocks


def layer_layout(model: torch.nn.Module) -> dict[str, dict[str, list[tuple[int, int]]]]:
    """``(address, bytes)`` of each layer's dense weights and of its experts, by address."""
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )

    experts = {
        id(param)
        for module in model.modules()
        if isinstance(getattr(module, "quant_method", None), FusedMoEMethodBase)
        for param in module.parameters()
    }
    layout: dict[str, dict[str, list[tuple[int, int]]]] = {}
    for name, param in model.named_parameters():
        data = param.data
        layer = _layer_prefix(name)
        nbytes = data.numel() * data.element_size()
        if layer is None or not data.is_cuda or nbytes < _PRESERVE_STORAGE_MAX_BYTES:
            continue
        kind = "experts" if id(param) in experts else "dense"
        where = layout.setdefault(layer, {"dense": [], "experts": []})[kind]
        where.append((int(data.data_ptr()), nbytes))
    return {
        layer: {kind: sorted(where) for kind, where in kinds.items()}
        for layer, kinds in layout.items()
    }



def _save_pool_samples(model: torch.nn.Module) -> None:
    """32 bytes from every 2 MiB of the target's weights, for tools/find_samples.c, and which layer reads them."""
    layout = layer_layout(model)
    if len(layout) < 40:
        return
    step, seen, addresses, samples = 2 << 20, set(), [], []
    for param in model.parameters():
        storage = param.data.untyped_storage()
        first = int(storage.data_ptr()) if param.data.is_cuda else 0
        if not first or first in seen or storage.nbytes() < step:
            continue
        seen.add(first)
        data = torch.empty(0, dtype=torch.uint8, device=param.device).set_(storage)
        at = -first % step
        number = (storage.nbytes() - 32 - at) // step + 1
        if number > 0:
            addresses += [first + at + i * step for i in range(number)]
            samples.append(data.as_strided((number, 32), (step, 1), at).cpu())
    Path("/tmp/pool-samples.bin").write_bytes(torch.cat(samples).numpy().tobytes())
    Path("/tmp/pool-samples.json").write_text(json.dumps({"addresses": addresses, "layers": layout}))


def bind_weight_arena(
    model: torch.nn.Module,
    device: torch.device,
    *,
    order13_sponge: bool = True,
    sponge_min_model_bytes: int = _SPONGE_MIN_MODEL_BYTES,
    buddyinfo_path: Path = Path("/proc/buddyinfo"),
    page_bytes: int | None = None,
    retain_sponge: bool = False,
) -> torch.Tensor | None:
    """Pack persistent CUDA model parameters into a 256-byte-aligned contiguous
    ``uint8`` arena (``model._direct_weight_arena``) before ``load_weights``.

    Parameters on ``FusedMoEMethodBase`` modules (which ``process_weights_after_loading``
    replaces layer by layer via ``replace_parameter``) keep individual storages so their
    pre-tile weights can be freed during post-processing, but are re-allocated largest
    first under the same Order-13 buddy sponge. Display carve-out tensors and file-backed
    ``load_view`` parameters are left untouched.

    In the pre-allocated pool the target's dense weights are not one arena: those of
    ``_LAYERS_PER_BLOCK`` layers lie in front of the experts of these layers. A Spark
    reads faster from one 64 GiB half of its memory than from both at once, and a layer
    reads its shared expert together with its routed experts.
    """
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )

    moe_storage_ptrs: set[int] = set()
    deferred_moe_param_ids: set[int] = set()
    first_moe_module_bytes: int = 0
    for module in model.modules():
        if isinstance(getattr(module, "quant_method", None), FusedMoEMethodBase):
            seen_first_mod_ptrs: set[int] = set()
            mod_large_bytes = 0
            for param in module.parameters(recurse=True):
                data = param.data
                if (
                    getattr(param, "_direct_deferred_alloc", False)
                    and data.device.type == "cuda"
                    and data.numel() > 0
                ):
                    deferred_moe_param_ids.add(id(param))
                    nb = int(data.numel() * data.element_size())
                    if nb > _PRESERVE_STORAGE_MAX_BYTES:
                        mod_large_bytes += nb
                elif (
                    data.device.type == "cuda"
                    and data.numel() > 0
                    and data.untyped_storage().nbytes() > 0
                ):
                    st = data.untyped_storage()
                    sptr = int(st.data_ptr())
                    moe_storage_ptrs.add(sptr)
                    nb = int(st.nbytes())
                    if nb > _PRESERVE_STORAGE_MAX_BYTES and sptr not in seen_first_mod_ptrs:
                        seen_first_mod_ptrs.add(sptr)
                        mod_large_bytes += nb
            if first_moe_module_bytes == 0 and mod_large_bytes > 0:
                first_moe_module_bytes = mod_large_bytes
    param = data = st = None  # type: ignore[assignment]

    arena_groups: dict[
        int,
        tuple[
            int,
            list[
                tuple[
                    torch.nn.Parameter, int, int, tuple[int, ...], tuple[int, ...]
                ]
            ],
        ],
    ] = {}
    moe_groups: dict[
        int,
        tuple[
            int,
            list[
                tuple[
                    torch.nn.Parameter, int, int, tuple[int, ...], tuple[int, ...]
                ]
            ],
        ],
    ] = {}
    offload_groups: dict[
        int,
        tuple[
            int,
            list[
                tuple[
                    torch.nn.Parameter, int, int, tuple[int, ...], tuple[int, ...]
                ]
            ],
        ],
    ] = {}
    layer_of: dict[int, str | None] = {}
    for name, param in model.named_parameters():
        if hasattr(param, "load_view"):
            continue
        data = param.data
        if (
            getattr(param, "_direct_deferred_alloc", False)
            and data.device.type == "cuda"
            and data.numel() > 0
        ):
            shape = tuple(data.shape)
            nbytes = data.numel() * data.element_size()
            ptr = -id(param)
            is_deferred_carveout = getattr(param, "_display_carveout_deferred", False)
            is_offload_arena = getattr(param, "_direct_offload_arena", False)
            if is_offload_arena:
                target = offload_groups
            elif id(param) in deferred_moe_param_ids or is_deferred_carveout:
                target = moe_groups
            else:
                target = arena_groups
            layer_of[ptr] = _layer_prefix(name)
            target[ptr] = (
                nbytes,
                [
                    (
                        param,
                        data.element_size(),
                        0,
                        shape,
                        _contiguous_strides(shape),
                    )
                ],
            )
            continue
        if data.device.type != "cuda" or data.numel() == 0:
            continue
        if any(display_carveout._holds(c, data) for c in display_carveout._carveouts):
            continue
        storage = data.untyped_storage()
        nbytes = storage.nbytes()
        if nbytes == 0:
            continue
        ptr = storage.data_ptr()
        is_deferred_carveout = getattr(param, "_display_carveout_deferred", False)
        is_offload_arena = getattr(param, "_direct_offload_arena", False)
        if is_offload_arena:
            target = offload_groups
        elif ptr in moe_storage_ptrs or is_deferred_carveout:
            target = moe_groups
        else:
            target = arena_groups
        if ptr not in target:
            target[ptr] = (nbytes, [])
            layer_of[ptr] = _layer_prefix(name)
        target[ptr][1].append(
            (
                param,
                data.element_size(),
                data.storage_offset(),
                tuple(data.shape),
                tuple(data.stride()),
            )
        )

    # Drop the final loop iteration's local references to the last parameter's
    # CUDA storage (e.g. lm_head.weight) before detaching & freeing scratch pools.
    param = data = storage = None  # type: ignore[assignment]
    if not arena_groups and not moe_groups and not offload_groups:
        return None

    arena_bytes = sum(
        _align_up(nbytes, _ARENA_ALIGN_BYTES) for nbytes, _ in arena_groups.values()
    )
    offload_bytes = sum(
        _align_up(nbytes, _ARENA_ALIGN_BYTES) for nbytes, _ in offload_groups.values()
    )
    moe_bytes = sum(nbytes for nbytes, _ in moe_groups.values())
    total_bytes = arena_bytes + offload_bytes + moe_bytes

    cpu_snapshots: dict[int, torch.Tensor] = {}
    empty_storage = torch.empty((0,), dtype=torch.uint8, device=device).untyped_storage()
    with torch.no_grad():
        for groups in (arena_groups, offload_groups, moe_groups):
            for ptr, (nbytes, views) in groups.items():
                if ptr < 0:
                    for param, _, _, _, _ in views:
                        param.set_(empty_storage, 0, (0,), (1,))
                    continue
                if nbytes <= _PRESERVE_STORAGE_MAX_BYTES:
                    orig_storage = views[0][0].data.untyped_storage()
                    src = torch.empty((0,), dtype=torch.uint8, device=device).set_(
                        orig_storage
                    )
                    cpu_copy = torch.empty((nbytes,), dtype=torch.uint8, device="cpu")
                    cpu_copy.copy_(src)
                    cpu_snapshots[ptr] = cpu_copy
                    del src, orig_storage
                for param, _, _, _, _ in views:
                    param.set_(empty_storage, 0, (0,), (1,))
        _refresh_module_weight_views(model)
    max_moe_bytes = max((nbytes for nbytes, _ in moe_groups.values()), default=0)

    # One-shot model-exact creation or sizing of the contiguous CUDA pool.
    global _PREALLOCATED_CUDA_POOL_RESIZE_CB
    resize_cb = _PREALLOCATED_CUDA_POOL_RESIZE_CB
    if (
        resize_cb is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
    ):
        _PREALLOCATED_CUDA_POOL_RESIZE_CB = None
        resize_cb(total_bytes, max_moe_bytes)

    cached_free_bytes = 0
    if (
        _PREALLOCATED_CUDA_POOL_BYTES > 0
        and device.type == "cuda"
        and torch.cuda.is_available()
    ):
        cached_free_bytes = max(
            0,
            int(torch.cuda.memory_reserved(device))
            - int(torch.cuda.memory_allocated(device)),
        )
    use_preallocated_pool = (
        _PREALLOCATED_CUDA_POOL_BYTES > 0
        and total_bytes >= sponge_min_model_bytes
        and cached_free_bytes >= total_bytes
    )
    global _PREALLOCATED_CUDA_POOL_RELEASE_CB
    if not use_preallocated_pool:
        release_cb = _PREALLOCATED_CUDA_POOL_RELEASE_CB
        _PREALLOCATED_CUDA_POOL_RELEASE_CB = None
        if release_cb is not None and _PREALLOCATED_CUDA_POOL_BYTES > 0:
            logger.info(
                "Pre-allocated CUDA pool has %.1f MiB cached free for %.1f MiB "
                "of weights; releasing pool before buddy-sponge fallback",
                cached_free_bytes / (1 << 20),
                total_bytes / (1 << 20),
            )
            release_cb()
        torch.accelerator.empty_cache()
    else:
        _PREALLOCATED_CUDA_POOL_RELEASE_CB = None
    post_load_allowance = max_moe_bytes + min(
        _SPONGE_POST_LOAD_SCRATCH_BYTES,
        max(total_bytes // 4, _GPU_HUGEPAGE_BYTES),
    )
    live_buddy = buddyinfo_path == Path("/proc/buddyinfo")
    pending_offload = _pending_offload_pool_bytes() if live_buddy else 0
    avail_pre_sponge = (
        max(0, _available_uma_or_gpu_bytes(device) - pending_offload)
        if live_buddy and retain_sponge
        else 0
    )
    can_retain_post_load = retain_sponge and (
        not live_buddy
        or avail_pre_sponge - total_bytes
        >= _SPONGE_POST_LOAD_HEADROOM_BYTES + post_load_allowance
    )
    sponge_required_bytes = (
        total_bytes + post_load_allowance if can_retain_post_load else total_bytes
    )
    sponge_target_bsz = 0
    if use_preallocated_pool:
        logger.info(
            "Pre-allocated CUDA pool has %.1f MiB cached free for %.1f MiB of "
            "weights; skipping buddy sponge (front_clean=%s)",
            cached_free_bytes / (1 << 20),
            total_bytes / (1 << 20),
            _PREALLOCATED_CUDA_POOL_FRONT_CLEAN,
        )
        sponge: list[torch.Tensor] = []
    else:
        if order13_sponge and total_bytes >= sponge_min_model_bytes:
            try:
                sponge_target_bsz, _, _ = select_buddy_sponge_target(
                    buddyinfo_path.read_text(encoding="utf-8"),
                    required_bytes=sponge_required_bytes,
                    page_bytes=page_bytes,
                )
            except OSError:
                sponge_target_bsz = 0
        sponge = (
            _allocate_order13_sponge(
                device,
                required_bytes=sponge_required_bytes,
                buddyinfo_path=buddyinfo_path,
                page_bytes=page_bytes,
            )
            if order13_sponge and total_bytes >= sponge_min_model_bytes
            else []
        )
    arena: torch.Tensor | None = None
    kept_sponge = False
    try:
        with torch.no_grad():
            def _alloc_arena(groups=arena_groups) -> torch.Tensor | None:
                nbytes_all = sum(
                    _align_up(nbytes, _ARENA_ALIGN_BYTES)
                    for nbytes, _ in groups.values()
                )
                if nbytes_all <= 0:
                    return None
                buf = torch.empty((nbytes_all,), dtype=torch.uint8, device=device)
                buf.zero_()
                arena_storage = buf.untyped_storage()
                offset = 0
                for ptr, (nbytes, views) in groups.items():
                    if ptr in cpu_snapshots:
                        buf[offset : offset + nbytes].copy_(cpu_snapshots.pop(ptr))
                    for param, elem_size, orig_offset, shape, stride in views:
                        param.set_(
                            arena_storage,
                            (offset // elem_size) + orig_offset,
                            shape,
                            stride,
                        )
                        param._direct_arena_backed = True
                        if hasattr(param, "_direct_deferred_alloc"):
                            delattr(param, "_direct_deferred_alloc")
                    offset += _align_up(nbytes, _ARENA_ALIGN_BYTES)
                return buf

            def _alloc_offload() -> None:
                if offload_bytes > 0:
                    # Allocate offloadable vision+aligner parameters in one
                    # dedicated contiguous storage NOT pinned on model._direct_weight_arena
                    # so VisionTowerOffloader._unbind_to_empty() drops the refcount
                    # to zero and returns the full block cleanly to CUDA / Linux.
                    off_buf = torch.empty(
                        (offload_bytes,), dtype=torch.uint8, device=device
                    )
                    off_buf.zero_()
                    off_storage = off_buf.untyped_storage()
                    off_offset = 0
                    for ptr, (nbytes, views) in offload_groups.items():
                        if ptr in cpu_snapshots:
                            off_buf[off_offset : off_offset + nbytes].copy_(
                                cpu_snapshots.pop(ptr)
                            )
                        for param, elem_size, orig_offset, shape, stride in views:
                            param.set_(
                                off_storage,
                                (off_offset // elem_size) + orig_offset,
                                shape,
                                stride,
                            )
                            if hasattr(param, "_direct_deferred_alloc"):
                                delattr(param, "_direct_deferred_alloc")
                        off_offset += _align_up(nbytes, _ARENA_ALIGN_BYTES)
                    del off_buf, off_storage

            def _alloc_moe(
                groups=moe_groups, *, preserve_module_order: bool = False
            ) -> None:
                ordered_items = (
                    list(groups.items())
                    if preserve_module_order
                    else sorted(
                        groups.items(), key=lambda item: item[1][0], reverse=True
                    )
                )
                for ptr, (nbytes, views) in ordered_items:
                    moe_buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
                    if ptr in cpu_snapshots:
                        moe_buf.copy_(cpu_snapshots.pop(ptr))
                    else:
                        moe_buf.zero_()
                    moe_storage = moe_buf.untyped_storage()
                    for param, _, orig_offset, shape, stride in views:
                        param.set_(moe_storage, orig_offset, shape, stride)
                        if hasattr(param, "_direct_deferred_alloc"):
                            delattr(param, "_direct_deferred_alloc")
                    del moe_buf, moe_storage

            global _PREALLOCATED_CUDA_POOL_GUARDED
            pool_range = _PREALLOCATED_CUDA_POOL_RANGE
            has_live_pool_range = (
                use_preallocated_pool
                and pool_range[1] > pool_range[0] > 0
                and device.type == "cuda"
            )
            if has_live_pool_range:
                # Physical layout inside Segment #1 on UMA hosts:
                #   [0 .. ~512 MiB)          : unprivileged Unmovable low-order prefix
                #   [512 MiB .. o13_end)     : contiguous 512 MiB Order-13 blocks
                #   [o13_end .. pool_end)    : descending Order-12..Order-5 tail
                # Guard the Unmovable front prefix, place the dense weights outside the
                # MoE layers (heads) first, reserve an Order-13 hot-tier window for
                # DSpark + WorkspaceManager, and leave one layer-sized repack slot ahead
                # of the layer blocks so post-load repacking dominoes monotonically.
                # Repacked experts are smaller, and what they free stays behind in
                # front of the next block: more blocks would leave smaller holes.
                live_free = max(
                    0,
                    int(torch.cuda.memory_reserved(device))
                    - int(torch.cuda.memory_allocated(device)),
                )
                slack_bytes = max(0, live_free - total_bytes)
                safety_bytes = 384 << 20
                repack_need = (
                    first_moe_module_bytes + (32 << 20)
                    if first_moe_module_bytes > 0
                    else 0
                )
                repack_guard: torch.Tensor | None = None
                if not _PREALLOCATED_CUDA_POOL_GUARDED:
                    _PREALLOCATED_CUDA_POOL_GUARDED = True
                    # Inside unprivileged containers /proc/pagetypeinfo is 0400, so
                    # always guard the <512 MiB Unmovable prefix when slack allows.
                    front_guard_bytes = 0
                    if slack_bytes >= repack_need + safety_bytes + (512 << 20):
                        front_guard_bytes = 510 << 20
                    elif slack_bytes >= repack_need + safety_bytes + (256 << 20):
                        front_guard_bytes = 254 << 20
                    if front_guard_bytes > 0:
                        fg = _alloc_in_pool_range(front_guard_bytes, device, pool_range)
                        if fg is not None:
                            model._direct_pool_front_guard = fg
                            slack_bytes = max(0, slack_bytes - front_guard_bytes)
                    rest, blocks = _split_into_layer_blocks(
                        arena_groups, moe_groups, layer_of
                    )
                    arena = _alloc_arena(rest[0])
                    hot_budget = max(0, slack_bytes - repack_need - safety_bytes)
                    hot_bytes = min(
                        int(4.25 * (1024**3)),
                        (hot_budget // (64 << 20)) * (64 << 20),
                    )
                    if retain_sponge and moe_groups and hot_bytes >= (256 << 20):
                        hg = _alloc_in_pool_range(hot_bytes, device, pool_range)
                        if hg is not None:
                            model._direct_hot_tier_guard = hg
                            slack_bytes = max(0, slack_bytes - hot_bytes)
                    if repack_need > 0 and slack_bytes >= repack_need + (128 << 20):
                        repack_guard = _alloc_in_pool_range(
                            repack_need, device, pool_range
                        )
                    in_order = repack_guard is not None
                    _alloc_offload()
                    _alloc_moe(rest[1], preserve_module_order=in_order)
                    layer_arenas = []
                    for dense, experts in blocks:
                        layer_arenas.append(_alloc_arena(dense))
                        _alloc_moe(experts, preserve_module_order=in_order)
                    model._direct_layer_arenas = layer_arenas
                    if arena is None:
                        arena = next((a for a in layer_arenas if a is not None), None)
                    del repack_guard
                else:
                    arena = _alloc_arena()
                    if repack_need > 0 and slack_bytes >= repack_need + (64 << 20):
                        repack_guard = _alloc_in_pool_range(
                            repack_need, device, pool_range
                        )
                    _alloc_offload()
                    _alloc_moe(preserve_module_order=(repack_guard is not None))
                    del repack_guard
            elif use_preallocated_pool and _PREALLOCATED_CUDA_POOL_FRONT_CLEAN:
                # Front of the pre-allocated segment is pure 512 MiB order-13
                # blocks: place the dense arena at the aligned front first.
                arena = _alloc_arena()
                _alloc_offload()
                _alloc_moe()
            else:
                # Either no pre-allocated pool or unsoaked Unmovable sub-O13
                # remains at offset 0: place temporary pre-tile MoE storages
                # first so the permanent dense arena lands in the 512 MiB band.
                _alloc_offload()
                _alloc_moe()
                arena = _alloc_arena()

            if arena is not None:
                model._direct_weight_arena = arena
            _refresh_module_weight_views(model)

        if sponge or total_bytes > 0:
            torch.accelerator.synchronize(device)
        if retain_sponge and sponge and live_buddy:
            sponge = _trim_sponge_for_post_load(
                sponge,
                device,
                target_bsz=sponge_target_bsz,
                buddyinfo_path=buddyinfo_path,
                page_bytes=page_bytes,
            )
        if retain_sponge and sponge:
            model._direct_buddy_sponge = sponge
            model._direct_buddy_sponge_target_bsz = sponge_target_bsz
            _SPONGE_HOLDERS.add(model)
            kept_sponge = True
    finally:
        cpu_snapshots.clear()
        if not kept_sponge:
            if sponge:
                sponge.clear()
            reclaim_uma_memory(device, synchronize=False)
        else:
            gc.collect()
            trim_host_heap()

    return arena


def _sync_tp_after_direct_weight_load(error: str | None = None) -> None:
    """Align TP ranks over the CPU/Gloo group after ``O_DIRECT`` weight I/O so
    heterogeneous NVMe read speeds across nodes never burn fail-closed RDMA
    collective timeouts during ``process_weights_after_loading`` (e.g.
    ``Engram.wkv.gather_sp_shards``). Exchanges per-rank error status so a rank
    that fails during weight I/O releases its peers immediately instead of
    stranding them on a one-sided barrier."""
    import torch.distributed as dist
    from vllm.distributed import get_tp_group, model_parallel_is_initialized

    if not model_parallel_is_initialized() or not dist.is_initialized():
        return
    tp_group = get_tp_group()
    world_size = int(getattr(tp_group, "world_size", 1) or 1)
    if world_size <= 1:
        return
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None:
        return
    outcomes: list[str | None] = [None] * world_size
    dist.all_gather_object(outcomes, error, group=cpu_group)
    if error is None:
        failures = [f"rank {idx}: {msg}" for idx, msg in enumerate(outcomes) if msg]
        if failures:
            raise RuntimeError(
                "peer TP rank failed during direct weight load: " + "; ".join(failures)
            )


class DirectModelLoader(DefaultModelLoader):
    """Route checkpoint views through an asynchronous O_DIRECT read ring."""

    def __init__(self, load_config):
        options = dict(load_config.model_loader_extra_config)
        self.io_threads = options.pop("io_threads", 8)
        self.weight_arena = bool(options.pop("weight_arena", True))
        self.order13_sponge = bool(options.pop("order13_sponge", True))
        if options.get("enable_multithread_load"):
            raise ValueError("the direct loader routes checkpoint shards in one thread")
        if load_config.safetensors_load_strategy not in (None, "lazy"):
            raise ValueError(
                "the direct loader's O_DIRECT reads use no safetensors read strategy"
            )
        super().__init__(
            dataclasses.replace(
                load_config,
                load_format="safetensors",
                model_loader_extra_config=options,
            )
        )
        self._session = None

    def create_model(self, vllm_config, model_config, prefix=""):
        device = torch.device(
            self.load_config.device or vllm_config.device_config.device
        )
        if self.weight_arena and device.type == "cuda":
            with defer_arena_weight_alloc():
                model = super().create_model(vllm_config, model_config, prefix)
            bind_weight_arena(
                model,
                device,
                order13_sponge=self.order13_sponge,
                retain_sponge=True,
            )
            return model
        model = super().create_model(vllm_config, model_config, prefix)
        if self.weight_arena:
            bind_weight_arena(
                model,
                device,
                order13_sponge=self.order13_sponge,
                retain_sponge=True,
            )
        return model

    def load_model(self, vllm_config, model_config, prefix=""):
        device = torch.device(
            self.load_config.device or vllm_config.device_config.device
        )
        if device.type != "cuda":
            raise ValueError("the direct loader requires a CUDA device")
        index = (
            torch.accelerator.current_device_index()
            if device.index is None
            else device.index
        )
        if not capabilities(index)["host_page_tables"]:
            raise RuntimeError(
                f"--load-format direct needs a GPU that reads pageable memory through "
                f"the host page tables, such as GB10, and CUDA device {index} does "
                f"not; it has no GPU-direct-storage path"
            )
        with (
            DirectWeightSession(index, io_threads=self.io_threads) as session,
            weight_transfer(session),
        ):
            self._session = session
            try:
                model = super().load_model(vllm_config, model_config, prefix)
                stats = session.stats()
            finally:
                self._session = None
        reclaim_uma_memory(device, synchronize=True)
        self._log_layer_layout(model)
        _save_pool_samples(model)
        from spark_ds41.expert_slots import GlobalExpertSlotPool

        active_pool = GlobalExpertSlotPool.get_active_pool()
        is_target_with_spec = (
            model_config is getattr(vllm_config, "model_config", None)
            and getattr(vllm_config, "speculative_config", None) is not None
        )
        if (
            active_pool is not None
            and not active_pool._allocated
            and not is_target_with_spec
        ):
            active_pool.finalize_allocation()
            reclaim_uma_memory(device, synchronize=False)
        seconds = (
            self.counter_after_loading_weights - self.counter_before_loading_weights
        )
        payload = stats["payload_bytes"] / 1e9
        logger.info(
            "Direct loader: weights loaded, %.2f GB of checkpoint payload in %.2f s "
            "(%.2f GB/s); %.2f GB read from disk, %.2f GB BF16 expanded in the ring, "
            "%.2f GB converted in the GPU scratch, %.2f GB copied by Torch",
            payload,
            seconds,
            payload / seconds if seconds > 0 else 0.0,
            stats["physical_bytes"] / 1e9,
            stats["bf16_expansion_bytes"] / 1e9,
            stats["transform_bytes"] / 1e9,
            stats["torch_copy_bytes"] / 1e9,
        )
        logger.debug("Direct loader I/O counters: %s", stats)
        return model

    @staticmethod
    def _log_layer_layout(model: torch.nn.Module) -> None:
        start, end = _PREALLOCATED_CUDA_POOL_RANGE
        if not end > start > 0:
            return
        logger.info(
            "[MiB from the start of the pool, MiB] of each layer's weights: %s",
            json.dumps(
                {
                    layer: {
                        kind: [
                            [round((address - start) / 2**20), round(nbytes / 2**20)]
                            for address, nbytes in where
                        ]
                        for kind, where in kinds.items()
                    }
                    for layer, kinds in layer_layout(model).items()
                }
            ),
        )

    @staticmethod
    def _needs_values(entry):
        return math.prod(entry.shape) == 1 or entry.name.rsplit(".", 1)[-1] in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        }

    def _file_backed_weights_iterator(self, files, source, index_path):
        session = self._session
        if session is None:
            raise RuntimeError("the direct loader reads weights only in load_model")
        names_by_path = None
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            indexed_paths = {}
            names_by_path = {}
            for name, indexed_file in weight_map.items():
                resolved_indexed = indexed_paths.get(indexed_file)
                if resolved_indexed is None:
                    resolved_indexed = (index_path.parent / indexed_file).resolve()
                    indexed_paths[indexed_file] = resolved_indexed
                names_by_path.setdefault(resolved_indexed, []).append(name)
        prefixes = getattr(source, "weight_name_prefixes", None)
        local_expert_ids = self.local_expert_ids
        file_filter = getattr(source, "file_weight_filter", None) or getattr(self, "_active_file_weight_filter", None)
        for path in files:
            resolved_path = Path(path).resolve()
            if names_by_path is not None:
                indexed_names = names_by_path.get(resolved_path, ())
                candidate_names = [
                    name
                    for name in indexed_names
                    if (not prefixes or name.startswith(prefixes))
                    and not should_skip_weight(name, local_expert_ids)
                ]
                if not candidate_names:
                    continue
                if not any(file_filter(name) for name in candidate_names):
                    allowed_names = set(candidate_names)
                    yield from session.weights(
                        [path],
                        prefix=source.prefix,
                        needs_values=self._needs_values,
                        skip=lambda name, allowed=allowed_names: name not in allowed,
                    )
                    continue
                allowed_indexed = set(candidate_names)
            else:
                allowed_indexed = None
            from spark_ds41.direct_io.weight_transfer import safetensors_file_sources, file_source_tensor
            sources = safetensors_file_sources(path)
            if allowed_indexed is not None:
                selected = [name for name in sorted(sources) if name in allowed_indexed]
            else:
                selected = [
                    name
                    for name in sorted(sources)
                    if (not prefixes or name.startswith(prefixes))
                    and not should_skip_weight(name, local_expert_ids)
                ]
            file_names = {name for name in selected if file_filter(name)}
            ordinary_names = {name for name in selected if name not in file_names}
            file_backed = (
                (source.prefix + name, file_source_tensor(sources[name]))
                for name in selected
                if name in file_names
            )
            # File-backed entries never enter the checkpoint direct reader, even
            # for mixed files or before metadata-value reads and routing.
            ordinary = (
                session.weights(
                    [path],
                    prefix=source.prefix,
                    needs_values=self._needs_values,
                    skip=lambda name, ordinary_names=ordinary_names: (
                        name not in ordinary_names
                    ),
                )
                if ordinary_names
                else ()
            )
            yield from heapq.merge(file_backed, ordinary, key=lambda item: item[0])

    def load_weights(self, model, model_config):
        from spark_ds41.direct_io.weight_transfer import finish_weight_transfers

        self._active_file_weight_filter = getattr(
            model, "checkpoint_file_weight_filter", None
        )
        try:
            self._init_ep_weight_filter(model, model_config)
            self._init_mm_encoder_only_weight_filter(model, model_config)
            try:
                loaded_weights = model.load_weights(
                    self.get_all_weights(model_config, model)
                )
                finish_weight_transfers()
            except BaseException as exc:
                if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    try:
                        _sync_tp_after_direct_weight_load(f"{type(exc).__name__}: {exc}")
                    except Exception:
                        logger.debug(
                            "TP cpu_group error-status sync failed while unwinding direct weight load failure",
                            exc_info=True,
                        )
                raise
            self.counter_after_loading_weights = time.perf_counter()
            logger.info_once(
                "Loading weights took %.2f seconds",
                self.counter_after_loading_weights
                - self.counter_before_loading_weights,
            )
            _sync_tp_after_direct_weight_load(None)
            default_enable_weights_track = (
                model_config.quantization is None and loaded_weights is not None
            )
            enable_weights_track = (
                self.enable_weights_track
                if self.enable_weights_track is not None
                else default_enable_weights_track
            )
            if enable_weights_track:
                self.track_weights_loading(model, loaded_weights)
        finally:
            self._active_file_weight_filter = None

    def _get_weights_iterator(self, source):
        session = self._session
        if session is None:
            raise RuntimeError("the direct loader reads weights only in load_model")
        folder, files, *_ = self._prepare_weights(
            source.model_or_path,
            source.subfolder,
            source.revision,
            False,
            source.allow_patterns_overrides,
            weight_name_prefixes=getattr(source, "weight_name_prefixes", None),
        )
        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()
        index_path = Path(folder) / SAFE_WEIGHTS_INDEX_NAME
        if (getattr(source, "file_weight_filter", None) or getattr(self, "_active_file_weight_filter", None)) is not None:
            yield from self._file_backed_weights_iterator(files, source, index_path)
            return
        yield from session.weights(
            files,
            prefixes=getattr(source, "weight_name_prefixes", None),
            prefix=source.prefix,
            index_path=index_path,
            needs_values=self._needs_values,
            skip=lambda name: should_skip_weight(name, self.local_expert_ids),
        )
