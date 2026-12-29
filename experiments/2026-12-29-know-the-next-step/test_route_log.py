"""usage: test_route_log.py FOLDER    In the image, with the GPU and FOLDER as /cache/route-log: three made-up steps through route_log.py, read back."""
import os, pickle, sys
open("/cache/route-log/mode", "w").write("all")
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import importlib.util
spec = importlib.util.spec_from_file_location("route_log", f"{sys.argv[1]}/route_log.py"); r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
class View:
    def __init__(s, i): s.view_id, s.nowait_decode, s.lookahead_submitted, s.lookahead_hits, s.expert_to_slot_np = i, i == 0, 1, 1, np.zeros(384, np.int32)
class Mod: stats = staticmethod(lambda reader: {"total_bytes_read": 5})
class Pool: views = [View(i) for i in range(41)]; bg_inflight_map = {}; _mod = Mod; _reader = None
class Dead: confidence = torch.rand(8, 7, device="cuda"); cut = torch.ones(8, dtype=torch.int32, device="cuda")
r.prepare(7, 4096, "cuda"); want = []
W = torch.ones(3, 41, 8, 6, device="cuda")
for k in range(3):
    r.drafter(torch.full((7, 4096), k + 1.0, dtype=torch.bfloat16, device="cuda")); r.target(torch.full((1, 4096), k + 2.0, dtype=torch.bfloat16, device="cuda"))
    r.stage(torch.arange(8, device="cuda") + k, torch.tensor([20 + k], device="cuda"), torch.tensor([0], device="cuda"), torch.tensor([0, 8], device="cuda"), Dead)
    xs = torch.randn(40, 8, 4096, device="cuda", dtype=torch.bfloat16); want.append(xs.view(torch.int16).cpu().numpy())
    w = W[k]
    for v in Pool.views[1:]: torch.cuda.synchronize(); r.layer(Pool, v, np.full((8, 6), v.view_id), np.array([0, 2, 99]), xs[v.view_id - 1], w[v.view_id])
got = []
with open("/cache/route-log/all.pkl", "rb") as f:
    while True:
        try: got.append(pickle.load(f)[2])
        except EOFError: break
x = np.memmap("/cache/route-log/all.inputs", np.int16, "r").reshape(-1, 40, 8, 4096)
assert len(got) == 3 and x.shape[0] == 3 and all((x[k] == want[k]).all() for k in range(3)) and [g["inputs"] for g in got] == [0, 1, 2]
value = lambda a: (a.astype(np.int32) << 16).view(np.float32)
assert [value(g["state"])[0, 0] for g in got] == [1, 2, 3] and [value(g["target"])[0, 0] for g in got] == [2, 3, 4] and [int(g["ids"][0]) for g in got] == [0, 1, 2] and int(Dead.cut.sum()) == 0
assert [g["drop"] for g in got] == [(0, [(0, 0, 1)] + [(1, k, 2) for k in range(6)]), (1, [(1, k, 2) for k in range(6)]), (2, [(2, 0, 3)])] and int((W == 0).sum()) == 7 + 6 + 1, [g["drop"] for g in got]
print("route_log: ok")
