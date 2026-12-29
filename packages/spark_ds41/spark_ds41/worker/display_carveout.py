# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Embedding, output-head, and decode-only weights in the GB10 display carve-out.

DGX Spark firmware reserves about 2 GiB at the top of physical memory for
display scanout surfaces (the DISPLAY_FRM carve-out). Linux and ordinary CUDA
allocations never use it, so on a headless node it sits idle; a text console
takes only its framebuffer (8 MiB at 1920x1080). The framebuffer can lie in the
middle of the reserve, and the driver gives out contiguous blocks only, so a
table can consist of several blocks behind one address. Calling NVIDIA's Resource
Manager directly on /dev/nvidiactl (NV_ESC_RM_ALLOC with
NV01_MEMORY_SYSTEM, NVOS32_ATTR2_ISO_YES, and 2 MiB huge pages),
exporting the RM handle via NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
and importing it through CUDA Virtual Memory Management
(cuMemImportFromShareableHandle + cuMemAddressReserve + cuMemMap +
cuMemSetAccess) maps scanout memory into CUDA without touching
/dev/dri/card0, avoiding DRM master contention and 16 MiB dumb-buffer
rounding while staying readable by kernels and direct_io.

Measured on GB10 (spark-ds41f:candidate-60), both RM scanout modes stream
at full speed (~251-257 GB/s sequential read) and deliver ~231-234 GB/s on
random 576-byte reads (versus ~10 GB/s on DRM dumb buffers and ~225 GB/s in
cudaMalloc). NVOS32_ATTR2_GPU_CACHEABLE_YES matches cudaMalloc
(1.00x) on large-M GEMMs that re-read weights (appropriate for embed_tokens,
packed lm_head.weight, markov_w1, and multi-token tables), while
NVOS32_ATTR2_GPU_CACHEABLE_NO bypasses L2 cache line allocation for
single-pass decode-only weights such as the 8-bit vocab screening matrix W_q
and DSpark routed-expert slabs (saving ~39 us on lm_head_greedy(M=6) vs.
caching W_q).

With display_carveout_weights=true mandatory vocabulary tables are
created in the carve-out when the model is built (allocate), so the
checkpoint streams straight into it and they never occupy ordinary memory: on
GB10, memory freed after loading stays charged to the process, so copying them
in after loading and freeing the originals would cost host memory for good.
Once loading is done, before any kernel plan or graph captures the weights,
the worker confirms that every mandatory vocabulary-sized weight of the served
model is in the carve-out and that no carve-out buffer was left behind by a
layer the model dropped. It refuses to start otherwise, or when the carve-out
cannot hold them.

Nothing writes the weights after loading, and nothing else can reach them:
the RM client, device, memory handles, and export file descriptor all close
immediately after CUDA VMM imports the handle, leaving no open RM control fd
and keeping the imported allocation private to the worker process (reclaimed by
the kernel on close() or process exit). The scanout heap never hands out a
range already in use: with a screen connected, no word of the tables changed
while the console wrote, the screen went dark, was switched off and on, and
showed new pictures, and one that found no room was refused
(experiments/2026-12-29-display-reserve-in-pieces). _MAX_TOTAL_BYTES leaves
64 MiB for a screen, including the picture it already shows, and _reserve_pieces
keeps the rest of them in one block, so that a screen can still change its
picture's size or be connected later. A driver fault or GPU reset could still
leave a stale mapping, so _CHECK_SECONDS above 0 turns on periodic side-stream
checksum verification; production leaves it at 0 for zero runtime overhead.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import math
import os
import signal
import threading
import time

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from spark_ds41.cluster_features import get_display_carveout_weights

logger = init_logger(__name__)

_REQUIRED = os.environ.get("SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS", "0") == "1"
_CONFIGURED_FROM_VLLM_CONFIG = False
_CHECK_SECONDS = 0.0


def configure_from_vllm_config(vllm_config: Any = None) -> bool:
    """Configure display carve-out weight requirement from ``vllm_config.additional_config``."""
    global _REQUIRED, _CONFIGURED_FROM_VLLM_CONFIG
    explicit = get_display_carveout_weights(vllm_config)
    if explicit is not None:
        _REQUIRED = bool(explicit)
        _CONFIGURED_FROM_VLLM_CONFIG = True
    elif _CONFIGURED_FROM_VLLM_CONFIG:
        _REQUIRED = os.environ.get("SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS", "0") == "1"
        _CONFIGURED_FROM_VLLM_CONFIG = False
    return _REQUIRED


configure_from_vllm_config()
# 16 MiB of 32-bit words per partial checksum (a 32 MiB int64 transient).
_CHECK_CHUNK_WORDS = 1 << 22
_RM_NODE = "/dev/nvidiactl"

# 2 MiB huge pages inside the scanout reserve match CUDA VMM mapping granularity.
_GRANULE = 2 << 20
# Vocabulary-sized tables (including DSpark's 60-64 MiB markov_w1) and
# decode-only DSpark routed-expert slabs; small embeddings stay where they are.
_MIN_WEIGHT_BYTES = 60 << 20
# Leave 64 MiB of the 2,032 MiB scanout reserve free for the console framebuffer.
_MAX_TOTAL_BYTES = 1968 << 20

# NVIDIA Resource Manager escape codes (nv_escape.h), class IDs (cl0000.h /
# cl0080.h / cl003e.h), and control commands (ctrl0000gpu.h / ctrl0000unix.h).
_NV_ESC_RM_FREE = 0x29
_NV_ESC_RM_CONTROL = 0x2A
_NV_ESC_RM_ALLOC = 0x2B

_NV01_ROOT = 0x0
_NV01_DEVICE_0 = 0x80
_NV01_MEMORY_SYSTEM = 0x3E

_NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS = 0x201
_NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 = 0x205
_NV0000_CTRL_CMD_GPU_ATTACH_IDS = 0x215
_NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID = 0x275
_NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD = 0x3D05

_NV0000_CTRL_GPU_ATTACH_ALL_PROBED_IDS = 0x0000FFFF
_NV0000_CTRL_GPU_INVALID_ID = 0xFFFFFFFF
_NV0000_CTRL_CMD_GPU_GET_UUID_FLAGS_BINARY_SHA1 = 0x2
_NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM = 1
_NV0000_GPU_MAX_GID_LENGTH = 256
_NV_MAX_DEVICES = 32

# Non-zero RM owner tag ('spk1') and memory attributes (nvos.h) for contiguous
# 2 MiB ISO scanout pages with selectable GPU L2 cacheability.
_RM_OWNER = 0x73706B31
_NVOS32_TYPE_IMAGE = 0
_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE = 0x00000100
_NVOS32_ATTR = (
    (3 << 23)  # NVOS32_ATTR_PAGE_SIZE_HUGE
    | (1 << 25)  # NVOS32_ATTR_LOCATION_PCI
    | (2 << 27)  # NVOS32_ATTR_PHYSICALITY_CONTIGUOUS
    | (1 << 29)  # NVOS32_ATTR_COHERENCY_CACHED
)
_NVOS32_ATTR2_BASE = (
    (1 << 18)  # NVOS32_ATTR2_ISO_YES
    | (1 << 20)  # NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB
)
_NVOS32_ATTR2_GPU_CACHEABLE_YES = 1 << 2
_NVOS32_ATTR2_GPU_CACHEABLE_NO = 2 << 2

_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

_HANDLE_DEVICE = 0x10001
_HANDLE_MEMORY = 0x20001


def _iowr(nr: int, size: int) -> int:
    return (3 << 30) | (size << 16) | (ord("F") << 8) | nr


class _NvOs21Params(ctypes.Structure):
    _fields_ = [
        ("hRoot", ctypes.c_uint32),
        ("hObjectParent", ctypes.c_uint32),
        ("hObjectNew", ctypes.c_uint32),
        ("hClass", ctypes.c_uint32),
        ("pAllocParms", ctypes.c_uint64),
        ("paramsSize", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class _NvOs00Params(ctypes.Structure):
    _fields_ = [
        ("hRoot", ctypes.c_uint32),
        ("hObjectParent", ctypes.c_uint32),
        ("hObjectOld", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class _NvOs54Params(ctypes.Structure):
    _fields_ = [
        ("hClient", ctypes.c_uint32),
        ("hObject", ctypes.c_uint32),
        ("cmd", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("params", ctypes.c_uint64),
        ("paramsSize", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class _Nv0000AllocParams(ctypes.Structure):
    _fields_ = [
        ("hClient", ctypes.c_uint32),
        ("processID", ctypes.c_uint32),
        ("processName", ctypes.c_char * 100),
        ("pOsPidInfo", ctypes.c_uint64),
    ]


class _Nv0080AllocParams(ctypes.Structure):
    _fields_ = [
        ("deviceId", ctypes.c_uint32),
        ("hClientShare", ctypes.c_uint32),
        ("hTargetClient", ctypes.c_uint32),
        ("hTargetDevice", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("vaSpaceSize", ctypes.c_uint64),
        ("vaStartInternal", ctypes.c_uint64),
        ("vaLimitInternal", ctypes.c_uint64),
        ("vaMode", ctypes.c_uint32),
    ]


class _NvMemoryAllocationParams(ctypes.Structure):
    _fields_ = [
        ("owner", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pitch", ctypes.c_int32),
        ("attr", ctypes.c_uint32),
        ("attr2", ctypes.c_uint32),
        ("format", ctypes.c_uint32),
        ("comprCovg", ctypes.c_uint32),
        ("zcullCovg", ctypes.c_uint32),
        ("rangeLo", ctypes.c_uint64),
        ("rangeHi", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("alignment", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("limit", ctypes.c_uint64),
        ("address", ctypes.c_uint64),
        ("ctagOffset", ctypes.c_uint32),
        ("hVASpace", ctypes.c_uint32),
        ("internalflags", ctypes.c_uint32),
        ("tag", ctypes.c_uint32),
        ("numaNode", ctypes.c_int32),
    ]


class _Nv0000AttachIdsParams(ctypes.Structure):
    _fields_ = [
        ("gpuIds", ctypes.c_uint32 * _NV_MAX_DEVICES),
        ("failedId", ctypes.c_uint32),
    ]


class _Nv0000AttachedIdsParams(ctypes.Structure):
    _fields_ = [("gpuIds", ctypes.c_uint32 * _NV_MAX_DEVICES)]


class _Nv0000GpuIdInfoV2Params(ctypes.Structure):
    _fields_ = [
        ("gpuId", ctypes.c_uint32),
        ("gpuFlags", ctypes.c_uint32),
        ("deviceInstance", ctypes.c_uint32),
        ("subDeviceInstance", ctypes.c_uint32),
        ("sliStatus", ctypes.c_uint32),
        ("boardId", ctypes.c_uint32),
        ("gpuInstance", ctypes.c_uint32),
        ("numaId", ctypes.c_int32),
    ]


class _Nv0000UuidFromGpuIdParams(ctypes.Structure):
    _fields_ = [
        ("gpuId", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("gpuUuid", ctypes.c_uint8 * _NV0000_GPU_MAX_GID_LENGTH),
        ("uuidStrLen", ctypes.c_uint32),
    ]


class _Nv0000CtrlOsUnixExportObjectToFdParams(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("hDevice", ctypes.c_uint32),
        ("hParent", ctypes.c_uint32),
        ("hObject", ctypes.c_uint32),
        ("fd", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


_libcuda = None


def _cuda():
    global _libcuda
    if _libcuda is None:
        _libcuda = ctypes.CDLL("libcuda.so.1")
    return _libcuda


def _check(cuda, status: int, what: str) -> None:
    if status:
        text = ctypes.c_char_p()
        cuda.cuGetErrorString(status, ctypes.byref(text))
        detail = text.value.decode() if text.value else status
        raise OSError(errno.ENOMEM, f"{what} failed: {detail}")


def _rm_alloc(
    ctl_fd: int, root: int, parent: int, new_obj: int, cls: int, params
) -> int:
    req = _NvOs21Params(
        hRoot=root,
        hObjectParent=parent,
        hObjectNew=new_obj,
        hClass=cls,
        pAllocParms=ctypes.addressof(params),
        paramsSize=ctypes.sizeof(params),
    )
    fcntl.ioctl(ctl_fd, _iowr(_NV_ESC_RM_ALLOC, ctypes.sizeof(req)), req)
    if req.status != 0:
        err = errno.ENOMEM if req.status == 0x51 else errno.EIO
        raise OSError(
            err, f"NV_ESC_RM_ALLOC(class={cls:#x}) failed: status={req.status:#x}"
        )
    return req.hObjectNew


def _rm_control(ctl_fd: int, client: int, obj: int, cmd: int, params) -> None:
    req = _NvOs54Params(
        hClient=client,
        hObject=obj,
        cmd=cmd,
        flags=0,
        params=ctypes.addressof(params),
        paramsSize=ctypes.sizeof(params),
    )
    fcntl.ioctl(ctl_fd, _iowr(_NV_ESC_RM_CONTROL, ctypes.sizeof(req)), req)
    if req.status != 0:
        raise OSError(
            errno.EIO,
            f"NV_ESC_RM_CONTROL(cmd={cmd:#x}) failed: status={req.status:#x}",
        )


def _rm_free(ctl_fd: int, root: int, parent: int, obj: int) -> None:
    req = _NvOs00Params(hRoot=root, hObjectParent=parent, hObjectOld=obj)
    with contextlib.suppress(OSError):
        fcntl.ioctl(ctl_fd, _iowr(_NV_ESC_RM_FREE, ctypes.sizeof(req)), req)


def _device_uuid(cuda, device_index: int) -> bytes:
    cu_dev = ctypes.c_int()
    _check(cuda, cuda.cuDeviceGet(ctypes.byref(cu_dev), device_index), "cuDeviceGet")
    cu_uuid = (ctypes.c_uint8 * 16)()
    get_uuid = getattr(cuda, "cuDeviceGetUuid_v2", cuda.cuDeviceGetUuid)
    _check(cuda, get_uuid(cu_uuid, cu_dev), "cuDeviceGetUuid")
    return bytes(cu_uuid)


def _resolve_device_instance(
    ctl_fd: int, hclient: int, cuda, device_index: int
) -> int:
    target_uuid = _device_uuid(cuda, device_index)
    attached = _Nv0000AttachedIdsParams()
    _rm_control(ctl_fd, hclient, hclient, _NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS, attached)
    for gpu_id in attached.gpuIds:
        if gpu_id == 0 or gpu_id == _NV0000_CTRL_GPU_INVALID_ID:
            continue
        uuid_req = _Nv0000UuidFromGpuIdParams(
            gpuId=gpu_id, flags=_NV0000_CTRL_CMD_GPU_GET_UUID_FLAGS_BINARY_SHA1
        )
        try:
            _rm_control(
                ctl_fd,
                hclient,
                hclient,
                _NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID,
                uuid_req,
            )
        except OSError:
            continue
        if bytes(uuid_req.gpuUuid[:16]) == target_uuid:
            info = _Nv0000GpuIdInfoV2Params(gpuId=gpu_id)
            _rm_control(
                ctl_fd, hclient, hclient, _NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, info
            )
            return int(info.deviceInstance)
    raise OSError(
        errno.ENODEV,
        f"No RM GPU matches CUDA device {device_index} UUID {target_uuid.hex()}",
    )


class _Piece:
    """Physical memory of one block: of the display's reserve, or ordinary GPU memory."""

    def __init__(self, handle: ctypes.c_uint64, nbytes: int, *, reserve: bool = True):
        self.handle = handle
        self.nbytes = nbytes
        self.reserve = reserve

    def release(self) -> None:
        if self.handle.value:
            _cuda().cuMemRelease(self.handle)
            self.handle = ctypes.c_uint64()


def _reserve_piece(nbytes: int, *, device_index: int, cacheable: bool) -> _Piece:
    """One contiguous block of the display's reserve, or OSError(ENOMEM).

    /dev/nvidiactl and all RM handles (client, device, memory, and export
    fd) close right after cuMemImportFromShareableHandle retains its own
    kernel reference to the exported object.
    """
    cuda = _cuda()
    handle = ctypes.c_uint64()
    ctl_fd = os.open(_RM_NODE, os.O_RDWR | os.O_CLOEXEC)
    hclient = 0
    hdev = 0
    hmem = 0
    export_fd = -1
    try:
        root_params = _Nv0000AllocParams()
        # Kernel upgrades NV01_ROOT allocation hObjectNew cleanly when 0.
        req = _NvOs21Params(
            hRoot=0,
            hObjectParent=0,
            hObjectNew=0,
            hClass=_NV01_ROOT,
            pAllocParms=ctypes.addressof(root_params),
            paramsSize=ctypes.sizeof(root_params),
        )
        fcntl.ioctl(ctl_fd, _iowr(_NV_ESC_RM_ALLOC, ctypes.sizeof(req)), req)
        if req.status != 0:
            raise OSError(
                errno.EIO,
                f"NV_ESC_RM_ALLOC(NV01_ROOT) failed: status={req.status:#x}",
            )
        hclient = req.hObjectNew

        attach = _Nv0000AttachIdsParams()
        attach.gpuIds[0] = _NV0000_CTRL_GPU_ATTACH_ALL_PROBED_IDS
        attach.gpuIds[1] = _NV0000_CTRL_GPU_INVALID_ID
        _rm_control(
            ctl_fd, hclient, hclient, _NV0000_CTRL_CMD_GPU_ATTACH_IDS, attach
        )

        device_instance = _resolve_device_instance(
            ctl_fd, hclient, cuda, device_index
        )
        dev_params = _Nv0080AllocParams(
            deviceId=device_instance, hClientShare=hclient
        )
        hdev = _rm_alloc(
            ctl_fd, hclient, hclient, _HANDLE_DEVICE, _NV01_DEVICE_0, dev_params
        )

        cache_attr = (
            _NVOS32_ATTR2_GPU_CACHEABLE_YES
            if cacheable
            else _NVOS32_ATTR2_GPU_CACHEABLE_NO
        )
        mem_params = _NvMemoryAllocationParams(
            owner=_RM_OWNER,
            type=_NVOS32_TYPE_IMAGE,
            flags=_NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE,
            attr=_NVOS32_ATTR,
            attr2=_NVOS32_ATTR2_BASE | cache_attr,
            size=nbytes,
            alignment=_GRANULE,
        )
        hmem = _rm_alloc(
            ctl_fd, hclient, hdev, _HANDLE_MEMORY, _NV01_MEMORY_SYSTEM, mem_params
        )

        export_fd = os.open(_RM_NODE, os.O_RDWR | os.O_CLOEXEC)
        export_params = _Nv0000CtrlOsUnixExportObjectToFdParams(
            type=_NV0000_CTRL_OS_UNIX_EXPORT_OBJECT_TYPE_RM,
            hDevice=hdev,
            hParent=hdev,
            hObject=hmem,
            fd=export_fd,
            flags=0,
        )
        _rm_control(
            ctl_fd,
            hclient,
            hclient,
            _NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
            export_params,
        )
        _check(
            cuda,
            cuda.cuMemImportFromShareableHandle(
                ctypes.byref(handle),
                ctypes.c_void_p(export_fd),
                _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            ),
            "cuMemImportFromShareableHandle",
        )
    finally:
        if export_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(export_fd)
        if hmem:
            _rm_free(ctl_fd, hclient, hdev, hmem)
        if hdev:
            _rm_free(ctl_fd, hclient, hclient, hdev)
        if hclient:
            _rm_free(ctl_fd, hclient, 0, hclient)
        os.close(ctl_fd)
    return _Piece(handle, nbytes)


def _ordinary_piece(nbytes: int, *, device_index: int) -> _Piece:
    """Ordinary GPU memory that can be mapped behind a piece of the reserve."""
    properties = _CUmemAllocationProp(
        type=_CU_MEM_ALLOCATION_TYPE_PINNED,
        location=_CUmemLocation(type=_CU_MEM_LOCATION_TYPE_DEVICE, id=device_index),
    )
    cuda, handle = _cuda(), ctypes.c_uint64()
    _check(
        cuda,
        cuda.cuMemCreate(
            ctypes.byref(handle),
            ctypes.c_size_t(nbytes),
            ctypes.byref(properties),
            ctypes.c_ulonglong(0),
        ),
        "cuMemCreate",
    )
    return _Piece(handle, nbytes, reserve=False)


def _split(
    nbytes: int, *, device_index: int, cacheable: bool, spill: bool
) -> list[_Piece]:
    """``nbytes`` of the display's reserve: one block, or several around what is in use.

    With ``spill`` what the reserve has no room for is ordinary memory; without it
    that is OSError(ENOMEM), and nothing stays allocated.
    """
    pieces: list[_Piece] = []
    left = size = nbytes
    try:
        while left:
            size = min(size, left)
            try:
                pieces.append(
                    _reserve_piece(size, device_index=device_index, cacheable=cacheable)
                )
                left -= size
            except OSError as error:
                if error.errno != errno.ENOMEM:
                    raise
                if size > _GRANULE:
                    size = -(-size // 2 // _GRANULE) * _GRANULE
                elif spill:
                    pieces.append(_ordinary_piece(left, device_index=device_index))
                    left = 0
                else:
                    raise
    except Exception:
        for piece in pieces:
            piece.release()
        raise
    return pieces


def _reserve_pieces(
    nbytes: int, *, device_index: int, cacheable: bool, spill: bool
) -> list[_Piece]:
    """``_split`` with one block kept free for a screen.

    The driver gives out contiguous blocks only, to a screen as well. So a block
    for its picture is held while the pieces are taken: all of the headroom, or as
    much of it as a picture already on the screen leaves, but no less than
    ``_MIN_PICTURE_BYTES``.
    """
    room = _CONSOLE_HEADROOM_BYTES
    while room >= _MIN_PICTURE_BYTES:
        smaller = room - _PICTURE_STEP_BYTES
        try:
            picture = _reserve_piece(room, device_index=device_index, cacheable=True)
            try:
                return _split(
                    nbytes,
                    device_index=device_index,
                    cacheable=cacheable,
                    spill=spill and smaller < _MIN_PICTURE_BYTES,
                )
            finally:
                picture.release()
        except OSError as error:
            if error.errno != errno.ENOMEM:
                raise
            refused = error
        room = smaller
    if spill:
        return [_ordinary_piece(nbytes, device_index=device_index)]
    raise refused


class _Carveout:
    """GPU memory at one address, in the display's reserve; alive for the process.

    It ends in ordinary memory if ``spill`` is set and the reserve has no room for all of it.
    ``shrink`` can later keep only the first ``keep`` bytes.
    """

    def __init__(
        self,
        nbytes: int,
        *,
        device_index: int = 0,
        cacheable: bool = True,
        keep: int | None = None,
        spill: bool = False,
    ):
        self.nbytes = self._address_bytes = nbytes
        self.device_index = device_index
        self.cacheable = cacheable
        self._closed = True
        self.pointer = ctypes.c_ulonglong()
        self.pieces: list[_Piece] = []
        self._mapped: list[_Piece] = []

        cuda = _cuda()
        torch.cuda.init()
        self._closed = False
        try:
            for part in (nbytes,) if not keep else (keep, nbytes - keep):
                self.pieces += _reserve_pieces(
                    part, device_index=device_index, cacheable=cacheable, spill=spill
                )
            _check(
                cuda,
                cuda.cuMemAddressReserve(
                    ctypes.byref(self.pointer),
                    ctypes.c_size_t(nbytes),
                    ctypes.c_size_t(_GRANULE),
                    ctypes.c_ulonglong(0),
                    ctypes.c_ulonglong(0),
                ),
                "cuMemAddressReserve",
            )
            address = self.pointer.value
            for piece in self.pieces:
                _check(
                    cuda,
                    cuda.cuMemMap(
                        ctypes.c_ulonglong(address),
                        ctypes.c_size_t(piece.nbytes),
                        ctypes.c_size_t(0),
                        piece.handle,
                        ctypes.c_ulonglong(0),
                    ),
                    "cuMemMap",
                )
                self._mapped.append(piece)
                address += piece.nbytes
            access = _CUmemAccessDesc(
                location=_CUmemLocation(
                    type=_CU_MEM_LOCATION_TYPE_DEVICE, id=device_index
                ),
                flags=_CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            )
            _check(
                cuda,
                cuda.cuMemSetAccess(
                    self.pointer,
                    ctypes.c_size_t(nbytes),
                    ctypes.byref(access),
                    ctypes.c_size_t(1),
                ),
                "cuMemSetAccess",
            )
        except Exception:
            self.close()
            raise

    @property
    def reserve_bytes(self) -> int:
        """How much of it lies in the display's reserve."""
        return sum(piece.nbytes for piece in self.pieces if piece.reserve)

    def shrink(self, nbytes: int) -> bool:
        """Give back what lies behind ``nbytes``, if a piece ends there. The GPU must be idle."""
        end, count = 0, 0
        while end < nbytes:
            end += self.pieces[count].nbytes
            count += 1
        if end != nbytes or count == len(self.pieces):
            return False
        self._drop(count)
        self.nbytes = nbytes
        return True

    def _drop(self, count: int) -> None:
        """Unmap and free all pieces but the first ``count``."""
        address = self.pointer.value + sum(piece.nbytes for piece in self._mapped)
        while len(self._mapped) > count:
            piece = self._mapped.pop()
            address -= piece.nbytes
            _cuda().cuMemUnmap(ctypes.c_ulonglong(address), ctypes.c_size_t(piece.nbytes))
        while len(self.pieces) > count:
            self.pieces.pop().release()

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        if self._mapped:
            torch.cuda.synchronize(self.device_index)  # no kernel may still use it
        self._drop(0)
        if self.pointer.value:
            _cuda().cuMemAddressFree(self.pointer, ctypes.c_size_t(self._address_bytes))
            self.pointer = ctypes.c_ulonglong()

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": (self.nbytes,),
            "typestr": "|i1",
            "data": (self.pointer.value, False),
            "version": 3,
            "strides": None,
        }


# One buffer per weight, alive for the whole process.
_carveouts: list[_Carveout] = []
# Minimum RM scanout reserve required to treat firmware as over-reserving
# display memory (2,032 MiB on BIOS 0ACUM018 vs. ~496 MiB on BIOS 0ACUM028).
# Below this threshold we probe descending sizes (keeping 64 MiB console
# headroom) so smaller reserves like 496 MiB on BIOS 0ACUM028 still host
# best-effort optional weights (e.g. Track 2 drafter heads, W_q) at 0 GiB
# main-RAM cost, while reserves below 128 MiB are skipped completely.
_MIN_OVER_RESERVED_BYTES = 768 << 20
_CONSOLE_HEADROOM_BYTES = 64 << 20
# One picture of 3840x2160 at 32 bits.
_MIN_PICTURE_BYTES = 32 << 20
_PICTURE_STEP_BYTES = 8 << 20
_OPTIONAL_MIN_WEIGHT_BYTES = 16 << 20
_PROBE_CANDIDATES_BYTES = (
    496 << 20,
    448 << 20,
    384 << 20,
    320 << 20,
    256 << 20,
    192 << 20,
    128 << 20,
)
_reserve_over_reserved: bool | None = None
_probed_usable_bytes: int | None = None
_best_effort_carveout: bool = False


def _probe_carveout_capacity(device_index: int) -> int:
    """Probe usable RM scanout capacity (leaving 64 MiB console headroom).

    Cached per process. A non-ENOMEM error (missing /dev/nvidiactl, permissions,
    ioctl failure) is re-raised so genuine RM faults still fail loudly when
    carve-out placement is required.
    """
    global _reserve_over_reserved, _probed_usable_bytes, _best_effort_carveout
    if _reserve_over_reserved is None:
        _probed_usable_bytes = None
        _best_effort_carveout = False
    if _probed_usable_bytes is not None:
        return _probed_usable_bytes
    try:
        _reserve_piece(
            _MIN_OVER_RESERVED_BYTES, device_index=device_index, cacheable=True
        ).release()
    except OSError as error:
        if error.errno != errno.ENOMEM:
            raise
        _reserve_over_reserved = False
        for cand in _PROBE_CANDIDATES_BYTES:
            try:
                _reserve_piece(
                    cand, device_index=device_index, cacheable=True
                ).release()
            except OSError as err2:
                if err2.errno == errno.ENOMEM:
                    continue
                raise
            usable = max(0, ((cand - _CONSOLE_HEADROOM_BYTES) // _GRANULE) * _GRANULE)
            _probed_usable_bytes = usable
            _best_effort_carveout = usable > 0
            logger.info(
                "Display carve-out reserve probed %d MiB free (%d MiB usable "
                "above %d MiB console floor); enabling best-effort carve-out placement",
                cand >> 20,
                usable >> 20,
                _CONSOLE_HEADROOM_BYTES >> 20,
            )
            return usable
        _probed_usable_bytes = 0
        _best_effort_carveout = False
        logger.info(
            "Display carve-out reserve is below %d MiB; leaving %s untouched "
            "and keeping weights in ordinary CUDA memory",
            _PROBE_CANDIDATES_BYTES[-1] >> 20,
            _RM_NODE,
        )
        return 0
    _reserve_over_reserved = True
    _best_effort_carveout = False
    _probed_usable_bytes = _MAX_TOTAL_BYTES
    return _MAX_TOTAL_BYTES


def _has_over_reserved_carveout(device_index: int) -> bool:
    return _probe_carveout_capacity(device_index) >= _MAX_TOTAL_BYTES


def usable_capacity_bytes() -> int | None:
    return _probed_usable_bytes


def required() -> bool:
    return _REQUIRED and _reserve_over_reserved is not False


def allocate(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
    *,
    optional: bool = False,
    cacheable: bool = True,
    allow_deferred: bool = False,
    packed: bool = False,
    spill: bool = False,
) -> torch.Tensor | None:
    """A vocabulary-sized weight created in its own carve-out buffer, or None.

    Returns None unless the carve-out is required (or optional=True and the
    RM scanout reserve can hold it), the device is CUDA and the weight reaches
    the vocabulary-sized threshold; the caller then allocates ordinary memory as
    usual. Loading writes the checkpoint straight into the returned tensor.

    When ``allow_deferred=True`` (and ``optional=False``), a weight that does
    not yet fit in the remaining carve-out capacity before 12-bit compaction
    returns None so the caller can load into an independent CUDA storage and
    promote into the carve-out after compaction, while still failing loudly if
    the carve-out RM path itself is unavailable or broken when required.

    ``packed`` marks a table that is packed into its first three quarters after
    loading, so that ``compact`` can give back the last one. With ``spill`` a
    table within the limit is placed in any case: what the reserve has no room
    for, because a screen or another program holds some of it, is ordinary memory.
    """
    device = torch.device(device)
    nbytes = math.prod(shape) * dtype.itemsize
    min_bytes = _OPTIONAL_MIN_WEIGHT_BYTES if optional else _MIN_WEIGHT_BYTES
    if device.type != "cuda" or nbytes < min_bytes:
        return None
    if not _REQUIRED and not optional:
        return None
    rounded = -(-nbytes // _GRANULE) * _GRANULE
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    try:
        cap = _probe_carveout_capacity(device_index)
    except OSError as error:
        if optional:
            return None
        raise RuntimeError(
            f"SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 but the display carve-out cannot "
            f"hold a {nbytes >> 20} MiB weight ({_RM_NODE}: {error})"
        ) from error
    cap = min(cap, _MAX_TOTAL_BYTES)
    if cap <= 0:
        return None
    if rounded > _MAX_TOTAL_BYTES:
        if optional or allow_deferred:
            return None
        raise RuntimeError(
            f"SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 but the display carve-out limit "
            f"({_MAX_TOTAL_BYTES >> 20} MiB) cannot hold a {nbytes >> 20} MiB weight"
        )
    if total_bytes() + rounded > cap:
        if optional or allow_deferred or _best_effort_carveout or total_bytes() > 0:
            # Best-effort / deferred fallback: allows smaller firmware reserves
            # (e.g. 432 MiB on BIOS 0ACUM028) and TP1 compact-before-promote
            # (embed_tokens 1010->758 MiB before moving compacted lm_head 758 MiB)
            # without crashing load.
            return None
        raise RuntimeError(
            f"SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 but the display carve-out limit "
            f"({cap >> 20} MiB) cannot hold a {nbytes >> 20} MiB weight"
        )
    try:
        carveout = _Carveout(
            rounded,
            device_index=device_index,
            cacheable=cacheable,
            keep=-(-nbytes * 3 // 4 // _GRANULE) * _GRANULE if packed else None,
            spill=spill,
        )
    except OSError as error:
        # A successful probe cannot reserve space for this allocation.
        # Deferred callers can retry promotion after weight compaction.
        if optional or _best_effort_carveout or (
            allow_deferred and error.errno == errno.ENOMEM
        ):
            _warn_refused(rounded, error)
            return None
        raise RuntimeError(
            f"SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 but the display carve-out cannot "
            f"hold a {nbytes >> 20} MiB weight ({_RM_NODE}: {error})"
        ) from error
    _carveouts.append(carveout)
    backing = torch.as_tensor(carveout, device=device)
    assert backing.data_ptr() == carveout.pointer.value
    return backing[:nbytes].view(dtype).view(shape)


def total_bytes() -> int:
    """Total bytes currently reserved across all active carve-out buffers."""
    return sum(carveout.reserve_bytes for carveout in _carveouts)


def _warn_refused(nbytes: int, error: OSError) -> None:
    logger.warning(
        "The display's reserve had no room for %d MiB, with %d MiB in use here (%s)",
        nbytes >> 20,
        total_bytes() >> 20,
        error,
    )


def compact(tensor: torch.Tensor) -> torch.Tensor:
    """Give back what a table no longer needs of its buffer after in-place packing.

    12-bit vocabulary packing leaves a table in the first three quarters of its
    buffer. A table created with ``packed=True`` has the last quarter in pieces
    of their own, so they go back to the reserve and nothing is copied. Any other
    tensor is returned as it is.

    tensor must be the only live view of the buffer: a caller that keeps other
    data behind it (the TileLang packed head's screening table) must not compact it.
    """
    nbytes = _nbytes(tensor)
    if not tensor.is_cuda or not tensor.is_contiguous() or nbytes <= 0:
        return tensor
    for carveout in _carveouts:
        if tensor.data_ptr() == carveout.pointer.value:
            torch.cuda.synchronize(tensor.device)
            if not carveout.shrink(-(-nbytes // _GRANULE) * _GRANULE):
                return tensor
            backing = torch.as_tensor(carveout, device=tensor.device)
            return backing[:nbytes].view(tensor.dtype).view(tensor.shape)
    return tensor


def move(tensor: torch.Tensor, *, cacheable: bool = False) -> torch.Tensor:
    """Move a prepared decode-only weight tensor into the carve-out if space permits.

    Used after process_weights_after_loading prepares a tile-major
    decode-only weight (such as DSpark's routed-expert w13_weight and
    w2_weight) when the remaining carve-out capacity within
    _MAX_TOTAL_BYTES can hold it. Defaults to uncached L2 streaming
    (GPU_CACHEABLE_NO) for single-pass decode weights.
    """
    nbytes = _nbytes(tensor)
    if (
        not (_REQUIRED or _best_effort_carveout)
        or not tensor.is_cuda
        or not tensor.is_contiguous()
        or nbytes < _MIN_WEIGHT_BYTES
    ):
        return tensor
    if any(_holds(carveout, tensor) for carveout in _carveouts):
        return tensor
    rounded = -(-nbytes // _GRANULE) * _GRANULE
    device_index = (
        tensor.device.index
        if tensor.device.index is not None
        else torch.cuda.current_device()
    )
    try:
        cap = min(_probe_carveout_capacity(device_index), _MAX_TOTAL_BYTES)
        if cap <= 0 or total_bytes() + rounded > cap:
            return tensor
        carveout = _Carveout(rounded, device_index=device_index, cacheable=cacheable)
    except OSError as error:
        _warn_refused(rounded, error)
        return tensor
    _carveouts.append(carveout)
    backing = torch.as_tensor(carveout, device=tensor.device)
    assert backing.data_ptr() == carveout.pointer.value
    out = backing[:nbytes].view(tensor.dtype).view(tensor.shape)
    out.copy_(tensor)
    torch.cuda.synchronize(tensor.device)
    return out


def _holds(carveout: _Carveout, tensor: torch.Tensor) -> bool:
    start = carveout.pointer.value
    return start <= tensor.data_ptr() < start + carveout.nbytes


def holds(tensor: torch.Tensor) -> bool:
    """Return True if tensor currently resides in an active display carve-out buffer."""
    return tensor.is_cuda and any(_holds(carveout, tensor) for carveout in _carveouts)


def _checksum(tensor: torch.Tensor) -> torch.Tensor:
    """The sum of the tensor's 32-bit words in 64 bits: any flipped bit changes it.

    Summed in chunks: a 64-bit sum casts its input first, which over a whole
    421 MiB table would allocate 842 MiB, and the check stream's allocator
    pool would keep it.
    """
    raw = tensor.detach().reshape(-1).view(torch.uint8)
    words = raw.view(torch.int32) if raw.numel() % 4 == 0 else raw
    parts = words.split(_CHECK_CHUNK_WORDS)
    return torch.stack([part.sum(dtype=torch.int64) for part in parts]).sum()


def _kill_worker(reason: str) -> None:
    """Stop the engine from a background thread: its executor sees the worker die."""
    logger.error("Stopping the worker: %s", reason)
    os.kill(os.getpid(), signal.SIGKILL)


class _IntegrityCheck:
    """Periodic checksums of the weights held in the carve-out (debug mode)."""

    def __init__(
        self,
        weights: list[tuple[str, torch.Tensor]],
        expected: list[int],
        device: torch.device,
        interval: float,
        on_failure=_kill_worker,
    ):
        self.weights = weights
        self.expected = expected
        self.device = device
        self.interval = interval
        self.on_failure = on_failure
        self.failure: str | None = None
        self.passed = 0
        self._started = False
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None

    def sums(self) -> list[int]:
        stream = (
            torch.cuda.stream(self._stream)
            if self._stream is not None
            else contextlib.nullcontext()
        )
        with stream:
            return torch.stack(
                [_checksum(weight) for _, weight in self.weights]
            ).tolist()

    def check(self) -> None:
        changed = [
            f"{name} (checksum {want:#x}, now {got:#x})"
            for (name, _), want, got in zip(self.weights, self.expected, self.sums())
            if want != got
        ]
        if changed:
            self.failure = "display carve-out weights changed: " + "; ".join(changed)
            logger.error("%s", self.failure)
            return
        self.passed += 1
        if self.passed == 1 or self.passed % 12 == 0:
            logger.info(
                "Display carve-out integrity check %d passed (every %g s)",
                self.passed,
                self.interval,
            )

    def start(self) -> None:
        if self._started or self.interval <= 0:
            return
        self._started = True
        threading.Thread(
            target=self._run, name="display-carveout-check", daemon=True
        ).start()

    def _run(self) -> None:
        with contextlib.suppress(Exception):
            from spark_ds41.worker.cpu_affinity import (
                pin_current_thread_for_worker_helper,
            )

            pin_current_thread_for_worker_helper("display-carveout-check")
        if self._stream is not None:
            torch.cuda.set_device(self.device)
        while self.failure is None:
            time.sleep(self.interval)
            try:
                self.check()
            except Exception as error:
                # A check that cannot run must not pass silently either.
                self.failure = f"display carve-out integrity check failed: {error!r}"
                logger.exception("Display carve-out integrity check failed")
        self.on_failure(self.failure)


_integrity: _IntegrityCheck | None = None


def start_checks() -> None:
    """Start the debug-mode periodic check, if on; called once after graph capture.

    Starting after the last capture keeps the check's side-stream work away
    from graph captures.
    """
    if _integrity is not None:
        _integrity.start()


def _nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _is_mandatory_vocab_module(module: torch.nn.Module) -> bool:
    return isinstance(module, VocabParallelEmbedding) or (
        isinstance(module, torch.nn.Embedding)
        and getattr(module, "_display_carveout_required", False)
    )


def streamed_weights(
    model: torch.nn.Module, *extra_models: torch.nn.Module | None
) -> list[tuple[str, torch.nn.Parameter]]:
    """Streamed carve-out weights across model and any extra_models, deduplicated.

    Includes every mandatory vocabulary-sized table (VocabParallelEmbedding
    and DSpark's markov_w1) plus any decode-only parameters moved into
    _carveouts after preparation. A drafter that aliases the target's
    modules shares their parameters, so each tensor appears once.
    """
    roots = [model, *(m for m in extra_models if m is not None)]
    found: dict[int, tuple[str, torch.nn.Parameter]] = {}
    for root in roots:
        for name, module in root.named_modules():
            if _is_mandatory_vocab_module(module):
                weight = getattr(module, "weight", None)
                if (
                    isinstance(weight, torch.nn.Parameter)
                    and weight.is_cuda
                    and weight.is_contiguous()
                    and _nbytes(weight) >= _MIN_WEIGHT_BYTES
                ):
                    label = f"{name}.weight" if name else "weight"
                    found.setdefault(weight.data_ptr(), (label, weight))
            screen_wq = getattr(module, "_carveout_screen_wq", None)
            if (
                isinstance(screen_wq, torch.Tensor)
                and screen_wq.is_cuda
                and screen_wq.is_contiguous()
                and any(_holds(carveout, screen_wq) for carveout in _carveouts)
            ):
                label = (
                    f"{name}._carveout_screen_wq"
                    if name
                    else "_carveout_screen_wq"
                )
                found.setdefault(screen_wq.data_ptr(), (label, screen_wq))
            for attr in ("_drafter_mxfp4_lm_weights", "_drafter_mxfp8_mw_weights"):
                tup = getattr(module, attr, None)
                if isinstance(tup, tuple):
                    for idx_t, t in enumerate(tup):
                        if (
                            isinstance(t, torch.Tensor)
                            and t.is_cuda
                            and t.is_contiguous()
                            and any(_holds(carveout, t) for carveout in _carveouts)
                        ):
                            label = f"{name}.{attr}[{idx_t}]" if name else f"{attr}[{idx_t}]"
                            found.setdefault(t.data_ptr(), (label, t))
        for name, param in root.named_parameters():
            if (
                param.is_cuda
                and param.is_contiguous()
                and any(_holds(carveout, param.data) for carveout in _carveouts)
            ):
                found.setdefault(param.data_ptr(), (name, param))
    return list(found.values())


def confirm_streamed_weights(
    model: torch.nn.Module,
    device: torch.device,
    *extra_models: torch.nn.Module | None,
) -> None:
    """Confirm the streamed weights loaded into the display carve-out.

    Every vocabulary-sized weight of the served model (and any drafter) must
    sit in a buffer from allocate, and every carve-out buffer must hold a
    live parameter of the served models.
    """
    assert ctypes.sizeof(_NvOs21Params) == 32
    assert ctypes.sizeof(_NvOs00Params) == 16
    assert ctypes.sizeof(_NvOs54Params) == 32
    assert ctypes.sizeof(_Nv0000AllocParams) == 120
    assert ctypes.sizeof(_Nv0080AllocParams) == 56
    assert ctypes.sizeof(_NvMemoryAllocationParams) == 128
    assert ctypes.sizeof(_Nv0000CtrlOsUnixExportObjectToFdParams) == 24
    assert ctypes.sizeof(_CUmemLocation) == 8
    assert ctypes.sizeof(_CUmemAccessDesc) == 12
    weights = streamed_weights(model, *extra_models)
    if not weights:
        raise RuntimeError(
            "SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 but the model has no "
            "vocabulary-sized embedding or output-head weights"
        )
    if _reserve_over_reserved is False and not _carveouts:
        return
    cap = min(_probed_usable_bytes or _MAX_TOTAL_BYTES, _MAX_TOTAL_BYTES)
    remaining = max(0, cap - total_bytes())
    held_weights: list[tuple[str, torch.nn.Parameter]] = []
    overflowed: list[tuple[str, int]] = []
    outside: list[str] = []
    for name, weight in weights:
        held_by = next((c for c in _carveouts if _holds(c, weight.data)), None)
        if held_by is not None:
            held_weights.append((name, weight))
            if held_by.nbytes > held_by.reserve_bytes:
                overflowed.append((name, held_by.nbytes - held_by.reserve_bytes))
        else:
            rounded = -(-_nbytes(weight) // _GRANULE) * _GRANULE
            if (_carveouts or _best_effort_carveout) and rounded > remaining:
                # The storage: a head packed in ordinary memory keeps all of it.
                overflowed.append((name, weight.data.untyped_storage().nbytes()))
            else:
                outside.append(name)
    if outside:
        raise RuntimeError(
            "SPARK_DS41F_DISPLAY_CARVEOUT_WEIGHTS=1 but these vocabulary-sized weights "
            f"were not created in the display carve-out: {', '.join(outside)}"
        )
    orphaned = [
        carveout
        for carveout in _carveouts
        if not any(_holds(carveout, weight.data) for _, weight in held_weights)
    ]
    if orphaned:
        # A vocabulary-sized layer built and then dropped would hold carve-out
        # space for nothing; placeholders the model replaces after loading
        # belong on the meta device.
        raise RuntimeError(
            f"{len(orphaned)} display carve-out buffers "
            f"({sum(c.nbytes for c in orphaned) >> 20} MiB) hold no weight of the "
            "served model; build placeholder layers on the meta device"
        )
    checking = _CHECK_SECONDS > 0
    if checking:
        global _integrity
        held = [(name, weight.data) for name, weight in held_weights]
        torch.cuda.synchronize(device)
        expected = [int(_checksum(weight)) for _, weight in held]
        _integrity = _IntegrityCheck(held, expected, device, _CHECK_SECONDS)
    logger.info(
        "Display carve-out holds %.1f MiB of streamed weights in %d buffers "
        "(%d pieces), loaded in place (%s); debug integrity check %s",
        total_bytes() / (1 << 20),
        len(_carveouts),
        sum(len(carveout.pieces) for carveout in _carveouts),
        ", ".join(name for name, _ in held_weights),
        f"every {_CHECK_SECONDS:g} s" if checking else "off",
    )
    if overflowed:
        logger.warning(
            "%.1f MiB of vocabulary tables are in ordinary memory, because the display's "
            "reserve (%d MiB usable, %d MiB in use) had no room for them: %s",
            sum(nbytes for _, nbytes in overflowed) / (1 << 20),
            cap >> 20,
            total_bytes() >> 20,
            ", ".join(f"{name} {nbytes / (1 << 20):.1f} MiB" for name, nbytes in overflowed),
        )
