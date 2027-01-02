#!/usr/bin/env python3
"""replay.py TRACE: the recorded allocations of one engine (settings.py) once more, in the same order, under other settings of PyTorch's allocator, without the model. Needs a GPU, not the engine.

Each setting runs in a process of its own. It begins with the segments and blocks that the engine had, and then asks and frees what the engine asked and freed. Without the engine's
own empty_cache() calls: what is kept is what the setting alone keeps. One line each: kept at the end and at most, how often the driver was asked, and the time that the calls took."""
import json, subprocess, sys, time

SETTINGS = ["garbage_collection_threshold:0.6", "roundup_power2_divisions:2", "roundup_power2_divisions:4", "roundup_power2_divisions:8", "roundup_power2_divisions:16", "max_split_size_mb:32", "max_split_size_mb:64",
            "max_split_size_mb:128", "large_segment_size_mb:64", "large_segment_size_mb:128", "large_segment_size_mb:256", "roundup_power2_divisions:4,large_segment_size_mb:128", "roundup_power2_divisions:4,max_split_size_mb:64"]


def replay(path, setting):
    import torch
    M, data = 1 << 20, json.load(open(path))
    torch.cuda.init(); streams, held = {}, {}
    def on(stream):
        if stream not in streams:
            streams[stream] = torch.cuda.default_stream() if not streams else torch.cuda.Stream()
        return torch.cuda.stream(streams[stream])
    new = lambda n: torch.empty(max(1, n), dtype=torch.uint8, device="cuda")
    unused = []
    for address, total, stream, pool, blocks in data["before"] or []:
        if pool != "(0, 0)" or not any(b[2] == "inactive" for b in blocks):
            continue  # full segments keep nothing free, and a recorded graph's pool is its own
        with on(stream):
            whole = new(total); del whole
            for at, size, state in blocks:
                (unused.append if state == "inactive" else lambda t, at=at: held.__setitem__(at, t))(new(size))
    unused.clear(); torch.cuda.synchronize()
    torch._C._accelerator_setAllocatorSettings(setting)
    start = torch.cuda.memory_allocated(); stats = torch.cuda.memory_stats(); most = kept_most = calls = 0; took = 0.0; worst = 0.0
    for action, at, size, stream, _ in data["trace"]:
        if action == "alloc":
            with on(stream):
                began = time.perf_counter(); held[at] = new(size); spent = time.perf_counter() - began
            took += spent; worst = max(worst, spent); calls += 1
            reserved = torch.cuda.memory_reserved(); used = torch.cuda.memory_allocated()
            most = max(most, reserved); kept_most = max(kept_most, reserved - used)
        elif action == "free_completed":
            held.pop(at, None)
    after = torch.cuda.memory_stats()
    print(f"{setting:58} kept at the end {(torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / M:6.0f} MiB, at most {kept_most / M:6.0f}, held from the driver at most {(most - start) / M:6.0f} above the start; "
          f"driver asked {after['num_device_alloc'] - stats['num_device_alloc']:4} times in {calls} calls, {1e3 * took:7.0f} ms in all, {1e3 * worst:5.1f} the longest", flush=True)


if len(sys.argv) > 2:
    replay(*sys.argv[1:3])
else:
    for setting in SETTINGS:
        subprocess.run([sys.executable, __file__, sys.argv[1], setting], check=False)
