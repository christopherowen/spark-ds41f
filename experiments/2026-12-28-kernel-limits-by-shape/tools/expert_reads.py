"""How near the routed experts come to the memory's speed, by rows: bytes of the experts a launch needs, over its time. `expert_reads.py SPARKS`

A cold launch reads every expert it needs once: 1.5 * inter * hidden bytes at 4 bits, and scales. Beside it the speed of a plain read of the same memory,
and the time of each kernel of the launch from the profiler.
"""
import sys

import torch
from torch.profiler import ProfilerActivity, profile

from ab import timed, buffers, FLUSH
from expert_tiers import DEVICE, EXPERTS, HIDDEN, TOPK, experts
from spark_ds41.tilelang import moe
from spark_ds41.tilelang.linear import cast_mxfp8
from vllm.config import VllmConfig, set_current_vllm_config

sparks = int(sys.argv[1])
inter, slotted = {1: 2304, 2: 1152, 3: 768, 4: 576}[sparks], sparks <= 2
gen = torch.Generator(device=DEVICE).manual_seed(28)
buffers.extend(torch.empty(size, dtype=torch.uint8, device="cuda") for size in (FLUSH, 1 << 20))
slots = {"expert_to_slot": torch.arange(EXPERTS, dtype=torch.int32, device=DEVICE)} if slotted else {}
with set_current_vllm_config(VllmConfig()):
    plan = moe.MoeExpertsV41Plan(EXPERTS, TOPK, HIDDEN, inter, swiglu_limit=10.0, idx_dtypes=(torch.int32,), num_slots=EXPERTS, narrow_codes=True, slot_map=slotted, world_size=sparks)
    plan.declare_kernels()
    weights = plan.prepare_weights(*experts(2 * inter, HIDDEN, gen), *experts(HIDDEN, inter, gen))
    plain = torch.randint(0, 9, (1 << 28,), device=DEVICE)  # 2 GiB
    us = sorted(timed(lambda i: plain.sum(), 1, "cold", None) for _ in range(9))[4]
    print(f"plain read {plain.numel() * 8 / us / 1e3:.0f} GB/s", flush=True)
    del plain
    each = 1.5 * inter * HIDDEN * (1 + 1 / 16)  # 4 bits a weight, a scale byte for 32 of them
    for rows in (1, 2, 3, 6, 12, 24, 48, 96, 256):
        sets = []
        for _ in range(8):
            tokens = cast_mxfp8((torch.randn((rows, HIDDEN), generator=gen, device=DEVICE) * 0.5).bfloat16())
            ids = torch.rand((rows, EXPERTS), generator=gen, device=DEVICE).topk(TOPK, dim=1).indices.int().contiguous()
            sets.append((tokens, ids, (torch.rand((rows, TOPK), generator=gen, device=DEVICE) + 0.1).contiguous(), torch.randn((rows, HIDDEN), generator=gen, device=DEVICE).bfloat16(),
                         torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=DEVICE)))
        needed = [s[1].unique().numel() for s in sets]
        run = lambda i: plan.run(sets[i][0], sets[i][1], sets[i][2], weights, sets[i][4], shared=sets[i][3], **slots)
        for i in range(8):
            run(i)
        times = [sorted(timed(lambda _: run(i), 1, "cold", None) for _ in range(7))[3] for i in range(8)]
        rate = sum(needed) * each / sum(times) / 1e3
        print(f"rows {rows} experts {sum(needed) / 8:.1f} us {sum(times) / 8:.0f} us an expert {sum(times) / sum(needed):.1f} GB/s {rate:.0f}", flush=True)
        with profile(activities=[ProfilerActivity.CUDA]) as seen:
            for i in range(8):
                buffers[0].zero_(); run(i)
            torch.cuda.synchronize()
        for e in sorted(seen.key_averages(), key=lambda e: -e.device_time_total)[:7]:
            print(f"    {e.device_time_total / 8:9.1f} us a run, {e.count / 8:.0f} launches  {e.key[:90]}", flush=True)
