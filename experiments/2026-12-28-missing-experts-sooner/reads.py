"""Reads of missing experts into staging pieces and into frames, with no kernel anywhere: what does the memory cost?

    reads.py PACKS ROUNDS      in the engine's image, no engine running

Microseconds from the call of submit_pool_reads: its return, the W1/W3 half in memory, all in memory."""
import os, statistics as st, sys, time
from pathlib import Path

import numpy as np
import torch

from spark_ds41.expert_slots.cache import ExpertPackMeta, GlobalExpertSlotPool, READS_BEFORE_LAUNCH_BYTES
from spark_ds41.tilelang.moe import MoeExpertsV41Plan

PACKS, ROUNDS = Path(sys.argv[1]), int(sys.argv[2])
device = torch.device("cuda", 0)
plan = MoeExpertsV41Plan(384, 6, 5120, 2304, swiglu_limit=10.0, out_dtype=torch.bfloat16, idx_dtypes=(torch.int64,), world_size=1, num_slots=700, slot_map=True)
meta = ExpertPackMeta.from_plan(plan)
pool = GlobalExpertSlotPool(meta, total_slots=700, slot_memory="device", device=device)
view = pool.register_layer(meta=meta, pack_path=sorted(PACKS.glob("layer_*.bin"))[0])
rng, now = np.random.default_rng(1), time.perf_counter_ns
file, mod, reader, stream = view._ensure_file_registered(), pool._mod, pool._reader, pool._consumer_stream()
frames = getattr(pool, "_frames", None)
print("buffers registered:", mod.stats(reader).get("buffers_registered"), "frames:", frames is not None)
os.sched_setaffinity(0, {19})
times = {}
for turn in range(ROUNDS + 5):
    for count in (1, 2, 5):
        for framed in rng.permutation([False, True] if frames else [False]):
            experts = rng.choice(384, count, replace=False).astype(np.int32)
            slots = rng.choice(700, count, replace=False).astype(np.int32)
            torch.cuda.synchronize()
            time.sleep(0.001)
            mod.drain_ready_cqes(reader, stream)
            t0 = now()
            used = mod.submit_pool_reads(reader, np.full(count, file, np.int32).tobytes(), experts.tobytes(), slots.tobytes(), False, b"",
                                         READS_BEFORE_LAUNCH_BYTES, *([frames.frame_of_host.data_ptr()] if framed else []))
            t1 = now()
            assert bool(used) == framed
            mod.wait_role(reader, mod.ROLE_W13, stream)
            t2 = now()
            mod.wait_role(reader, mod.ROLE_W2, stream)
            t3 = now()
            mod.drain_ready_cqes(reader, stream)
            if turn >= 5:
                times.setdefault((count, bool(framed)), []).append([(t - t0) / 1e3 for t in (t1, t2, t3)])
for (count, framed), rows in sorted(times.items()):
    print(f"{count} missing, {'frames ' if framed else 'staging'}: " + "  ".join(f"{st.median(c):7.0f} ({st.mean(c):6.0f})" for c in zip(*rows)))
pool.close()
