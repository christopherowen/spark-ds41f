"""Smoke test of spark_nanwatch on one GPU with stand-in model classes.

Runs the wrapped stand-ins eagerly, captures a CUDA graph of the model forward at 8
padded rows, and replays it: a NaN in a padding row must not be reported; a NaN
injected at layer 2's attention output must be reported at L2.attn_out first, with the
later checkpoints at the same step and nothing before it.

    SPARK_NANWATCH=1 SPARK_NANWATCH_INJECT_LAYER=2 SPARK_NANWATCH_EVERY=4 \
      python3 -I smoke_nanwatch.py OUT_DIR
"""

import json
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spark_nanwatch as nw  # noqa: E402

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
nw.OUT_DIR = out_dir
nw.INJECT_FILE = os.path.join(out_dir, "inject")
H, LAYERS, ROWS = 64, 4, 8
dev = torch.device("cuda")


class Attn:
    def __init__(self, i):
        self.layer_id, self.is_draft = i, False

    def __call__(self, *a, **k):
        return self.forward(*a, **k)

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        return self.x_q * 0.5  # as the projections read mHC pre's MXFP8 copy


class MoE:
    def __call__(self, *a, **k):
        return self.forward(*a, **k)

    def forward(self, hidden_states, input_ids=None, *, reduce_scatter_rows=None):
        return hidden_states + 1.0


class MHC:
    def pre(self, residual, *args, **kwargs):
        return residual * 1.0, None, None, torch.empty_like(residual), None, None


class Layer:
    def __init__(self, i):
        self.attn, self.ffn, self.mhc = Attn(i), MoE(), MHC()

    def __call__(self, *a, **k):
        return self.forward(*a, **k)

    def forward(self, x, positions, input_ids, pre_mix=None, post_mix=None,
                res_mix=None, residual=None, engram_hashes=None, engram_mask=None,
                ced_indices=None, sp_rows=None, **kwargs):
        if isinstance(x, list):
            x, pre_mix, post_mix, res_mix, residual = x.pop(), x.pop(), x.pop(), x.pop(), x.pop()
        if residual is None:
            residual = x
        residual = self.mhc.pre(residual + x)[0]
        # As with write_bf16=False: the BF16 attention input is never written (NaN
        # here) and attention reads the side copy; the watch must not flag the input.
        self.attn.x_q = residual
        a = self.attn(positions, torch.empty_like(residual).fill_(float("nan")), None)
        f = self.ffn(a, input_ids)
        return f, residual, None, None, None


class Model:
    def __init__(self):
        self.layers = [Layer(i) for i in range(LAYERS)]
        self.emb = torch.randn(100, H, device=dev, dtype=torch.bfloat16)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        h = self.emb[input_ids]
        residual = res_mix = post_mix = pre_mix = None
        for layer in self.layers:
            carry = [residual, res_mix, post_mix, pre_mix, h]
            h, residual, post_mix, res_mix, pre_mix = layer(carry, positions, input_ids, None,
                                                            None, None, None, None, None)
        return h + residual


class Runner:
    def prepare_attn(self, input_batch):
        return None, None


fake_model = types.SimpleNamespace(DeepseekV4Model=Model, DeepseekV4DecoderLayer=Layer)
nw._patch_model(fake_model)
nw._patch_attention(types.SimpleNamespace(DeepseekV4Attention=Attn))
nw._patch_moe(types.SimpleNamespace(DeepseekV4MoE=MoE))
nw._patch_runner(types.SimpleNamespace(GPUModelRunner=Runner))
nw._patch_mhc(types.SimpleNamespace(TileKernelsMHC=MHC))

model, runner = Model(), Runner()
ids = torch.zeros(ROWS, dtype=torch.int64, device=dev)
pos = torch.arange(ROWS, device=dev)
model.forward(ids, pos, None)  # eager: allocates the watch state
assert nw.STATE["t"] is not None, "state not allocated"

stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    model.forward(ids, pos, None)
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_out = model.forward(ids, pos, None)


def batch(n):
    import numpy as np

    return types.SimpleNamespace(
        num_tokens=n, num_tokens_after_padding=ROWS, num_reqs=1, req_ids=["req-a"],
        num_scheduled_tokens=np.array([n]), num_computed_tokens_np=np.array([100]),
    )


# 1. padding rows hold NaN: not an event.
model.emb[7].fill_(float("nan"))
ids[5:] = 7
for _ in range(4):
    runner.prepare_attn(batch(5))
    graph.replay()
# 2. inject at layer 2 in one step.
open(nw.INJECT_FILE, "w").close()
for _ in range(4):
    runner.prepare_attn(batch(5))
    graph.replay()
torch.cuda.synchronize()

records = [json.loads(line) for line in open(os.path.join(out_dir, "rank0.jsonl"))]
events = [r for r in records if r["kind"] == "event"]
assert len(events) == 1, events
ev = events[0]
first = ev["nonfinite"][0]
assert first["slot"] == "L2.attn_out" and first["row"] == 0, ev["nonfinite"]
slots = [e["slot"] for e in ev["nonfinite"]]
assert all(e["step"] == first["step"] for e in ev["nonfinite"]), ev["nonfinite"]
assert not any(s.startswith(("L0.", "L1.", "embed")) or s == "L2.pre_res" for s in slots), slots
assert first["step"] == nw.STATE["injected"][0], (first, nw.STATE["injected"])
assert ev["requests"] and ev["requests"][0]["reqs"] == ["req-a"], ev["requests"]
print("event slots:", slots)
print("smoke ok: padding NaN ignored, injection found at L2.attn_out, step", first["step"])
