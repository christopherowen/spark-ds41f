"""Runs inside the engine's process (sys.remote_exec, after the counted requests), for steps_trace.py: once empty, so the profiler is loaded; then for each request named below from steps-NAME.start to steps-NAME.stop.
It writes a trace only while 2.5 GiB of memory are free."""
import threading


def _steps():
    import os, time, traceback
    d = "/cache/ds41_kv_nvme/steps-"
    free = lambda: next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
    def until(path, seconds):
        end = time.time() + seconds
        while time.time() < end and not os.path.exists(path): time.sleep(0.005)
        return os.path.exists(path)
    def note(name, text):
        with open(d + "part", "w") as out: out.write(text + "\n")
        os.rename(d + "part", d + name)
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]): time.sleep(0.05)
        note("ready", "ok")
        for name in ("copy", "prose"):
            if not until(d + name + ".start", 150): note(name + ".done", "never started"); continue
            p = profile(activities=[ProfilerActivity.CUDA]); p.start(); note(name + ".on", str(time.time()))
            until(d + name + ".stop", 20); p.stop(); left = free()
            if left > 2.5: p.export_chrome_trace(d + name + ".json"); note(name + ".done", f"ok, {left:.2f} GiB free before writing, {free():.2f} after")
            else: note(name + ".done", f"not written: {left:.2f} GiB free")
            del p
    except BaseException:
        text = traceback.format_exc()
        for name in ("ready", "copy.done", "prose.done"): note(name, text)


threading.Thread(target=_steps, daemon=True).start()
