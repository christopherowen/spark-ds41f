"""usage: trial.py STEPS_DIR OUT_DIR    A small made-up recording and model (width 320, 4,000 tokens) from the first positions of a real one, to try the scripts on the CPU before the real run: DATA=OUT_DIR MODEL=OUT_DIR DEV=cpu WIDTH=320 TURNS=0.01."""
import json, sys
import numpy as np, torch
from safetensors.torch import save_file
src, out = sys.argv[1:3]; W, V = 320, 4000; z = np.load(f"{src}/steps.npz"); torch.manual_seed(0); g = np.random.default_rng(0)
ask = z["ask"]; first = np.r_[True, ask[1:] != ask[:-1]]; begin = np.maximum.accumulate(np.where(first, np.arange(len(ask)), 0)); pick = (np.arange(len(ask)) - begin < 50) & (ask < 14)
one = ("ask", "at", "n", "ids", "conf", "routes", "missing", "input", "t", "cutoff", "price"); d = {k: z[k][pick] if k in one else z[k] for k in z.files}; d["ids"] = np.where(d["ids"] >= 0, d["ids"] % V, -1); P = int(pick.sum()); np.savez(f"{out}/steps.npz", **d)
bits = lambda *s: torch.randn(*s).to(torch.bfloat16).view(torch.int16).numpy()
np.save(f"{out}/state.npy", bits(P, 7, W)); np.save(f"{out}/target.npy", bits(P, W)); np.save(f"{out}/own.npy", abs(g.normal(size=(P, 7, 5))).astype(np.float32)); np.save(f"{out}/sure.npy", abs(g.normal(size=(P, 5))).astype(np.float32))
for l in range(40): np.save(f"{out}/x{l:02d}.npy", bits(P, 6, W))
t = {"embed.weight": torch.randn(V, W), "head.weight": torch.randn(V, W), "mtp.2.markov_head.embed.weight": torch.randn(V, 256), "mtp.2.markov_head.head.weight": torch.randn(V, 256)}
for l in range(40): t |= {f"layers.{l}.ffn.gate.weight": torch.randn(384, W), f"layers.{l}.ffn.gate.bias": torch.randn(384) * .01, f"layers.{l}.ffn_norm.weight": torch.rand(W) + .5}
save_file({k: v.contiguous() for k, v in t.items()}, f"{out}/m.safetensors"); json.dump({"weight_map": {k: "m.safetensors" for k in t}}, open(f"{out}/model.safetensors.index.json", "w")); print(P, "positions")
