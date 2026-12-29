"""Runs inside the engine's process (sys.remote_exec, after the counted requests): records every kernel and copy of the GPU with PyTorch's profiler until kernels.off exists, 90 s at most,
and every 20 ms which layer asked for experts last. Kernels run a little later under it; its times are for shares, not for speeds."""
import threading


def _trace():
    import json, os, time, traceback
    d = "/cache/ds41_kv_nvme/kernels"
    try:
        import numpy as np
        from torch.profiler import ProfilerActivity, profile
        from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
        pool, p = GlobalExpertSlotPool.get_active_pool(), profile(activities=[ProfilerActivity.CUDA]); p.start()
        open(d + ".on", "w").close(); end = time.time() + 90
        with open(d + "-layers.jsonl", "w") as out:
            while time.time() < end and not os.path.exists(d + ".off"):
                out.write(json.dumps([time.time(), int(pool.slot_owner_layer[int(np.argmax(pool.slot_last_call))])]) + "\n"); out.flush(); time.sleep(0.02)
        p.stop(); p.export_chrome_trace(d + "-trace.json"); note = "ok"
    except BaseException:
        note = traceback.format_exc()
    with open(d + ".part", "w") as out: out.write(note + "\n")
    os.rename(d + ".part", d + ".done")


threading.Thread(target=_trace, daemon=True).start()
