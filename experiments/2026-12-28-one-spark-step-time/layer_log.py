"""Measurement only: the host's times in each decode layer, as JSON lines [what, start, end, ...] (perf_counter ns)
in /trace/layers.jsonl. synced: the routes are on the CPU. split: hits and misses known (hits, misses, live rows).
demand, background: reads handed to the drive (experts). wait: for a read (role). run: the experts' kernels launched."""
import json
import time

now = time.perf_counter_ns
events = []


def note(*event):
    events.append(event)
    if len(events) >= 1000:
        with open("/trace/layers.jsonl", "a") as f:
            f.writelines(json.dumps(e) + "\n" for e in events)
        events.clear()


def synced():
    t = now()
    note("synced", t, t)
    return t


def run(plan, name="run"):
    t = now()
    note("run", t, t)
    return getattr(plan, name)


class wrap:
    def __init__(self, module):
        self._module = module
        for name in dir(module):
            if not name.startswith("__") and name not in ("decode_split_routes", "submit_pool_reads", "wait_role"):
                setattr(self, name, getattr(module, name))

    def decode_split_routes(self, *a):
        t = now(); r = self._module.decode_split_routes(*a)
        note("split", t, now(), int(r[0]), int(r[1]), int(r[3]))
        return r

    def submit_pool_reads(self, reader, files, experts, slots, background, promoted=b""):
        t = now(); r = self._module.submit_pool_reads(reader, files, experts, slots, background, promoted)
        note("background" if background else "demand", t, now(), len(experts) // 4, len(promoted) // 4)
        return r

    def wait_role(self, reader, role, stream):
        t = now(); r = self._module.wait_role(reader, role, stream)
        note("wait", t, now(), int(role))
        return r
