"""Smoke test of spark_nanwatch's cache-write mode on one GPU with stand-in classes.

    SPARK_NANWATCH=1 SPARK_NANWATCH_CACHE=1 SPARK_NANWATCH_INJECT_LAYER=99 \
      SPARK_NANWATCH_EVERY=4 python3 -I smoke_cache.py OUT_DIR

A CUDA graph of a decode-like forward (front projection, compressor, index keys, four
layers, 8 padded rows) is replayed:

1. steps 1-4: NaN in padding rows (row >= the step's 5 tokens): no event;
2. steps 5-8: in the injected step, layer 3's compressor latent row 1 goes NaN (its
   values do not): one event, first ``L3.c_lat`` row 1, then ``L3.ikey`` (keys come from
   the latent), nothing at other layers and no hidden-state event;
3. steps 9-12, eager sequence-parallel prefill of 16 tokens: this rank holds global rows
   8 to 11 and its layer 1 projection's local row 2 is NaN; layer 0's compressor values
   row 12 are NaN: ``L1.proj`` row 10, ``L0.c_val``, ``L0.c_lat`` and ``L0.ikey`` row 12.
"""

import json
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spark_nanwatch as nw  # noqa: E402

assert nw.CACHE, "run with SPARK_NANWATCH_CACHE=1"
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
nw.OUT_DIR = out_dir
nw.INJECT_FILE = os.path.join(out_dir, "inject")
H, LAYERS, ROWS = 64, 4, 8
dev = torch.device("cuda")


class Comp:
    def __init__(self, i):
        self.prefix = f"model.layers.{i}.attn.compressor"
        self.layer = i
        self._values = torch.zeros(64, H, device=dev, dtype=torch.bfloat16)
        self._latent = torch.zeros(64, H, device=dev, dtype=torch.bfloat16)

    def _forward_tilelang(self, rows, metadata, state_metadata, *, values=None, **kw):
        v = self._values if values is None else values
        self._latent[:rows].copy_(v[:rows] * 0.5)
        if self.layer == 3:
            tt = nw.STATE["t"]
            self._latent[1:2].copy_(torch.where(tt["inj"] > 0, tt["nan"], self._latent[1:2]))


class Attn:
    def __init__(self, i):
        self.layer_id, self.is_draft = i, False
        self.compressor = Comp(i)
        self.keys = None

    def _front(self, qr_kv, positions, sp_rows=None):
        return qr_kv * 1.0, qr_kv + 1.0, None

    def _sp_front(self, sp_rows, hidden_states, qr_kv, positions):
        return None

    def forward_mqa(self, q, kv, positions, output, **kw):
        return output

    def forward(self, positions, hidden_states, llama_4_scaling=None):
        return hidden_states

    def _write_index_keys(self, key, slot_mapping, positions=None):
        self.keys = key


class Runner:
    def prepare_attn(self, input_batch):
        return None, None


nw._patch_attention(types.SimpleNamespace(DeepseekV4Attention=Attn))
nw._patch_tl_attention(types.SimpleNamespace(DeepseekV41TileLangAttention=Attn))
nw._patch_compressor(types.SimpleNamespace(DeepseekCompressor=Comp))
nw._patch_runner(types.SimpleNamespace(GPUModelRunner=Runner))
assert nw._ensure(dev), "state not allocated"
layers = [Attn(i) for i in range(LAYERS)]
runner = Runner()
x = torch.randn(ROWS, H, device=dev, dtype=torch.bfloat16)
pos = torch.arange(ROWS, device=dev)


def decode_forward():
    for attn in layers:
        attn._front(x, pos)
        attn.compressor._values[:ROWS].copy_(x)
        attn.compressor._forward_tilelang(ROWS, None, None)
        attn._write_index_keys(attn.compressor._latent[:ROWS] * 2.0, None, positions=pos)


decode_forward()
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    decode_forward()
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    decode_forward()


def batch(n, rows=ROWS):
    import numpy as np

    return types.SimpleNamespace(
        num_tokens=n, num_tokens_after_padding=rows, num_reqs=1, req_ids=["req-a"],
        num_scheduled_tokens=np.array([n]), num_computed_tokens_np=np.array([100]),
        query_start_loc_np=np.array([0, n]),
    )


# 1. padding rows NaN: no event.
x[5:].fill_(float("nan"))
for _ in range(4):
    runner.prepare_attn(batch(5))
    graph.replay()
# 2. layer 3's compressor latent row 1 NaN in the injected step.
open(nw.INJECT_FILE, "w").close()
for _ in range(4):
    runner.prepare_attn(batch(5))
    graph.replay()
torch.cuda.synchronize()
# 3. eager sequence-parallel prefill of 16 tokens; this rank holds rows 8-11.
sp = types.SimpleNamespace(start=8, real_rows=4, local_rows=4, num_tokens=16)
for i in range(4):
    runner.prepare_attn(batch(16, 16))
    if i == 0:
        local = torch.randn(4, H, device=dev, dtype=torch.bfloat16)
        local[2].fill_(float("nan"))
        layers[1]._sp_front(sp, None, local, None)
        values = torch.randn(16, H, device=dev, dtype=torch.bfloat16)
        values[12].fill_(float("inf"))
        layers[0].compressor._forward_tilelang(16, None, None, values=values)
        layers[0]._write_index_keys(layers[0].compressor._latent[:16] * 2.0, None, positions=pos)
torch.cuda.synchronize()

records = [json.loads(line) for line in open(os.path.join(out_dir, "rank0.jsonl"))]
events = [r for r in records if r["kind"] == "event"]
assert len(events) == 2, events
inj, spev = events
assert not inj["nonfinite"] and not spev["nonfinite"], (inj["nonfinite"], spev["nonfinite"])
slots = [(e["slot"], e["row"], e["step"]) for e in inj["cache"]]
step = nw.STATE["injected"][0]
assert slots == [("L3.c_lat", 1, step), ("L3.ikey", 1, step)], slots
assert inj["requests"][0]["qsl"] == [0, 5], inj["requests"]
sp_slots = sorted((e["slot"], e["row"]) for e in spev["cache"])
assert sp_slots == [("L0.c_lat", 12), ("L0.c_val", 12), ("L0.ikey", 12), ("L1.proj", 10)], sp_slots
print("decode event:", slots)
print("sp prefill event:", sp_slots)
print("smoke ok: padding ignored, latent-only NaN caught at the write, SP rows mapped to global rows")
