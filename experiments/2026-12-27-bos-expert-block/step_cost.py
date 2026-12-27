"""GPU time the redo adds to a step. Run in the image with no engine up: once with the image's files, once with this branch's.

router   one layer's routing (the router tests' gate, 384 experts), microseconds a call
marks    this branch only: marking the rows to do again, and giving the routers their ids; once a step"""
import statistics, sys, time

import torch

sys.path.insert(0, "/w")
from spark_ds41.tilelang import router as R
from tests.kernels.moe.test_deepseek_v41_tilelang_router import _Gate

new = hasattr(R, "REDO_ROW_ID")
from vllm.v1.worker.workspace import init_workspace_manager

init_workspace_manager(torch.device("cuda"))


def micros(call, n=3000, rounds=9):
    out = []
    for r in range(rounds + 2):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n):
            call()
        torch.cuda.synchronize(); out.append((time.perf_counter() - t) / n * 1e6)
    return f"{statistics.median(out[2:]):.2f} us ({min(out[2:]):.2f}-{max(out[2:]):.2f})"


gate = _Gate(384, seed=9)
bias = torch.randn(384, device="cuda") * 0.1
kw = dict(gate=gate, top_k=6, global_num_experts=384, e_score_correction_bias=bias, renormalize=True, routed_scaling_factor=1.5, scoring_func="sqrtsoftplus",
          bias_vl=torch.nn.Parameter(bias.clone(), requires_grad=False), image_sentinel_lo=129264, image_sentinel_count=1)
if new:
    kw["sink_experts"] = (18, 243)
for rows in (1, 6, 24, 96, 512):
    router = R.TileLangGateRouter(**kw); router.declare_kernels()
    x = torch.randn(rows, 5120, device="cuda").to(torch.bfloat16); ids = torch.randint(1, 1000, (rows,), device="cuda")
    print("branch" if new else "image", "router", rows, "rows:", micros(lambda: router._compute_routing(None, x, None, input_ids=ids)), flush=True)
if new:
    from spark_ds41.sampling import tilelang_sampling as S
    ids = torch.randint(1, 1000, (24,), device="cuda"); marks = torch.zeros(32816, dtype=torch.bool, device="cuda")
    start = torch.arange(0, 30, 6, dtype=torch.int32, device="cuda"); slots = torch.arange(4, device="cuda")
    tries = torch.zeros(8, dtype=torch.int32, device="cuda"); dec = torch.ones(8, dtype=torch.int8, device="cuda")
    print("branch mark rows:", micros(lambda: S.sink_redo_rows(start, slots, tries, dec, marks)), flush=True)
    print("branch route ids:", micros(lambda: torch.where(marks[:24], R.REDO_ROW_ID, ids)), flush=True)
