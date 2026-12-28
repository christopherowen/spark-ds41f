"""Lists an engine's GPU tensors by who holds them. tensor_list.pth starts it in every Python
process of the test profiles that mount it; it waits for /cache/memory/list-tensors and then
writes /cache/memory/tensors-PID.txt."""
import collections, gc, os, sys, threading, time


def _list(path):
    import torch
    seen, holders = {}, collections.defaultdict(set)

    def add(value, name, depth=0):
        if issubclass(type(value), torch.Tensor):
            try:
                if value.device.type != "cuda":
                    return
                storage = value.untyped_storage()
                seen[storage.data_ptr()] = max(seen.get(storage.data_ptr(), 0), storage.nbytes())
                holders[storage.data_ptr()].add(f"{name} {str(value.dtype)[6:]}{list(value.shape)}")
            except Exception:
                pass
        elif depth < 2 and type(value) in (list, tuple):
            for item in value[:200]:
                add(item, name + "[]", depth + 1)
        elif depth < 2 and type(value) is dict:
            for key, item in list(value.items())[:200]:
                add(item, f"{name}[{str(key)[:30]}]", depth + 1)

    gc.unfreeze()  # the engine freezes what it started with, which hides it from the list
    for thing in gc.get_objects():
        try:
            if issubclass(type(thing), torch.Tensor):  # isinstance would load lazy modules
                add(thing, "?")
                continue
            held = object.__getattribute__(thing, "__dict__")
        except Exception:
            continue
        if type(held) is dict and not issubclass(type(thing), type(sys)):
            for key, value in list(held.items()):
                add(value, f"{type(thing).__name__}.{key}")
    kinds = collections.defaultdict(lambda: [0, 0])
    for pointer, size in seen.items():
        names = sorted(n for n in holders[pointer] if not n.startswith("?")) or sorted(holders[pointer])
        entry = kinds[" | ".join(names[:3])[:260]]
        entry[0] += size
        entry[1] += 1
    with open(path, "w") as f:
        print(f"torch: allocated {torch.cuda.memory_allocated() >> 20} MiB, reserved "
              f"{torch.cuda.memory_reserved() >> 20}; listed {sum(seen.values()) >> 20} MiB", file=f)
        for name, (size, count) in sorted(kinds.items(), key=lambda x: -x[1][0]):
            if size >= 1 << 20:
                print(f"{size / 2**20:9.1f} MiB {count:5d} x {name}", file=f)


def _wait():
    while True:
        time.sleep(2)
        if os.path.exists("/cache/memory/list-tensors") and "torch" in sys.modules:
            try:
                _list(f"/cache/memory/tensors-{os.getpid()}.txt")
            except Exception as error:
                print("tensor list failed:", error, file=sys.stderr, flush=True)
            return


threading.Thread(target=_wait, daemon=True, name="tensor-list").start()
