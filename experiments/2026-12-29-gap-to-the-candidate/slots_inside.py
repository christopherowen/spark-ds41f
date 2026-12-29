"""Runs inside the engine's process (sys.remote_exec, after the counted requests): for two minutes, every 20 ms, how many expert slots each layer holds and which layer ran last."""
import threading


def _sample():
    import json, time
    import numpy as np
    from spark_ds41.expert_slots.cache import GlobalExpertSlotPool
    pool, end = GlobalExpertSlotPool.get_active_pool(), time.time() + 120
    with open("/cache/ds41_kv_nvme/slots.jsonl", "w") as out:
        while time.time() < end:
            owner = pool.slot_owner_layer.copy(); last = int(np.argmax(pool.slot_last_call))
            out.write(json.dumps([time.time(), int((owner < 0).sum()), int(owner[last]), np.bincount(owner[owner >= 0], minlength=43).tolist()]) + "\n"); out.flush(); time.sleep(0.02)


threading.Thread(target=_sample, daemon=True).start()
