"""region.py: how the SparkNet that is installed here takes DirectMesh's exchange region, with real CUDA memory and without a second node.

The setup is made to fail where the network would start. At that point the region exists, so /proc/self/smaps shows whether Linux may age its
pages; after the failure it shows whether the region was released."""
import ctypes
import gc
from pathlib import Path
from unittest import mock

import torch
from sparknet.oneshot import mesh

seen = {}


def flags(address: int) -> set[str] | None:
    inside = False
    for line in Path("/proc/self/smaps").read_text().splitlines():
        head, _, rest = line.partition(" ")
        if not head.endswith(":"):
            start, stop = (int(part, 16) for part in head.split("-"))
            inside = start <= address < stop
        elif inside and head == "VmFlags:":
            return set(rest.split())
    return None


def registered(address: int) -> bool:
    """cudaHostGetFlags knows only registered memory. cudaHostGetDevicePointer accepts every address on these machines."""
    return ctypes.CDLL("libcudart.so").cudaHostGetFlags(ctypes.byref(ctypes.c_uint()), ctypes.c_void_p(address)) == 0


def create(*args):
    address = getattr(args[3], "value", args[3])
    seen.update(address=address, bytes=int(getattr(args[4], "value", args[4])), flags=flags(address), registered=registered(address))


lib = mock.MagicMock()
lib.roce_mesh_worker_ctrl_bytes.return_value = 65536
lib.roce_mesh_blob_bytes.return_value = 64
lib.roce_mesh_create.side_effect = create
torch.zeros(1, device="cuda")
with mock.patch.multiple(mesh, _load_proxy_library=lambda: lib, _bind_mesh_symbols=lambda _lib: None, _subnets_from_env=lambda: None,
                         _resolve_hca_topology=lambda **_: (("hca",), ((), ("hca",)), 1)):
    try:
        mesh.DirectMesh(store=mock.MagicMock(), rank=0, world_size=2, slab_bytes=64 << 20)
        raise SystemExit("the setup did not fail")
    except RuntimeError as error:
        assert "roce_mesh_create failed" in str(error), error
gc.collect()
locked, released = "lo" in seen["flags"], seen["registered"] and not registered(seen["address"])
print(f"exchange region of {seen['bytes'] >> 20} MiB: {'locked' if locked else 'NOT locked, Linux may age its pages'}; "
      f"after a failed setup: {'released' if released else 'STILL registered'}")
raise SystemExit(0 if locked and released else 1)
