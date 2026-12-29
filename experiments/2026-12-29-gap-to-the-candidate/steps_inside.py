"""Runs inside the engine's process (sys.remote_exec, after the counted requests), for steps_trace.py: for each request named below it records every kernel from steps-NAME.start to steps-NAME.stop.
CUPTI's own bindings and kernels alone: PyTorch's profiler also keeps every copy and call, and took 1.7 GiB for 20 steps, because each expert comes in about 21 copies.
Writes steps-NAME.tsv.gz: "kernel", start (s, wall), duration (us), stream, graph node, correlation, "None", name."""
import threading


def _steps():
    import gzip, os, time, traceback
    d = "/cache/ds41_kv_nvme/steps-"
    def until(path, seconds):
        end = time.time() + seconds
        while time.time() < end and not os.path.exists(path): time.sleep(0.005)
        return os.path.exists(path)
    def note(name, text):
        with open(d + "part", "w") as out: out.write(text + "\n")
        os.rename(d + "part", d + name)
    try:
        from cupti import cupti
        kernel, records = cupti.ActivityKind.CONCURRENT_KERNEL, []
        def requested(): return 8 << 20, 0
        def completed(activities):
            for a in activities:
                if a.kind == kernel: records.append((a.start, a.end, a.stream_id, a.graph_node_id, a.correlation_id, a.name))
        p = cupti.SubscriberParams(); p.struct_size = cupti.SUBSCRIBER_PARAMS_SIZE; p.subscriber_name = "steps"
        handle = cupti.subscribe_v2(None, None, p.ptr); cupti.activity_register_callbacks_v2(handle, requested, completed)
        def on(): cupti.activity_enable_v2(handle, kernel, 0)
        def off(): cupti.activity_disable_v2(handle, kernel, 0); cupti.activity_flush_all(1)
        on(); time.sleep(0.05); off(); note("ready", "ok")
        for name in ("copy", "prose"):
            if not until(d + name + ".start", 150): note(name + ".done", "never started"); continue
            records.clear(); on(); note(name + ".on", str(time.time())); until(d + name + ".stop", 20)
            shift = time.time_ns() - cupti.get_timestamp_v2(handle); off(); time.sleep(0.5)
            with gzip.open(d + "part.gz", "wt", 3) as out:
                for s, e, *more, kernel_name in sorted(records): out.write("\t".join(map(str, ("kernel", f"{(s + shift) / 1e9:.6f}", (e - s) / 1e3, *more, None, kernel_name[:160]))) + "\n")
            os.rename(d + "part.gz", d + name + ".tsv.gz"); note(name + ".done", f"ok, {len(records)} kernels")
        cupti.unsubscribe(handle)
    except BaseException:
        text = traceback.format_exc()
        for name in ("ready", "copy.done", "prose.done"): note(name, text)


threading.Thread(target=_steps, daemon=True).start()
