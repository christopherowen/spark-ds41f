"""GPU checks for the optional first-entry path, with two local Flash-1214 shards."""

import json
import sys
from types import SimpleNamespace as Record

import torch
from safetensors import safe_open


def main():
    from spark_ds41.model.model import DeepseekV4DecoderLayer
    from spark_ds41.tilelang.embedding_mix import entry, maybe_entry, prepare

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    with safe_open(sys.argv[1], framework="pt", device="cpu") as f:
        rows = f.get_tensor("embed.weight").clone().cuda()
    with safe_open(sys.argv[2], framework="pt", device="cpu") as f:
        def read(name):
            return f.get_tensor("layers.0." + name).clone().cuda()

        fn = read("hc_attn_fn")
        base = read("hc_attn_base")
        scale = read("hc_attn_scale")
        weight = read("attn_norm.weight")

    class Lookup:
        tp_size = 1

        def __call__(self, ids):
            return rows[ids.clamp_min(0).long()]

    layer = Record(
        hc_attn_fn=fn, hc_attn_scale=scale, hc_attn_base=base,
        hc_attn_fn_broadcast=fn.view(24, 4, 5120).sum(1),
        engram=None, attn_norm=Record(weight=weight), _direct_roce=False,
    )
    model = Record(
        layers=[layer], start_layer=0, end_layer=1, embed_tokens=Lookup(),
        config=Record(
            hidden_size=5120, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
            rms_norm_eps=1e-20, vocab_size=len(rows),
        ),
    )
    ref = prepare(model, "reference")
    assert ref.shape == (len(rows) + 1, 25)
    meta = prepare(model, "math")
    assert meta.shape == (len(rows) + 1, 26)
    ids = torch.tensor([0, 5583, 11023, 14555, 9857, 0, len(rows) - 1], device="cuda")
    x = rows[ids]
    baseline = entry(ids, x, meta, weight)
    control = entry(ids, x, ref, weight)
    want = (x.float() * ref[ids, 24:25] * weight.float()).bfloat16()
    assert torch.equal(control[3], want)
    assert torch.equal(control[4], ref[ids, :4])
    assert maybe_entry(None, x, meta, weight) is None
    assert maybe_entry(ids, x, None, weight) is None
    assert maybe_entry(ids[:-1], x, meta, weight) is None
    assert maybe_entry(ids[::2], x[:4], meta, weight) is None

    def buffers(a):
        return (*a[:5], a[5].values[:len(a[0])], a[5].scales[:len(a[0])])

    def same(a, b):
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))

    # Slice a prompt across ranks, including a tail with no real rows.
    for width in (2, 3, 8):
        for start in range(0, len(ids) + width, width):
            real = min(width, max(0, len(ids) - start))
            sp = Record(start=start, num_tokens=len(ids), real_rows=real, local_rows=width)
            local = torch.zeros((width, 5120), device="cuda", dtype=torch.bfloat16)
            local[:real] = x[start:start + real]
            got = maybe_entry(ids, local, meta, weight, sp=sp)
            for a, b in zip(buffers(got), buffers(baseline)):
                assert same(a[:real], b[start:start + real])
            assert not torch.count_nonzero(got[3][real:])
            if real < width:
                assert torch.equal(got[4][real], meta[-1, :4])

    # Pre-capture all kernel variants and replay with changed IDs in fixed buffers.
    tk = ids.int().clone()
    inp = x.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for wb in (True, False):
            maybe_entry(tk, inp, meta, weight, write_bf16=wb)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                saved = maybe_entry(tk, inp, meta, weight, write_bf16=wb)
            for perm in (ids.flip(0), ids.roll(1), ids):
                tk.copy_(perm)
                inp.copy_(rows[perm])
                graph.replay()
                truth = entry(perm, rows[perm], meta, weight)
                for k, (a, b) in enumerate(zip(buffers(saved), buffers(truth))):
                    if wb or k != 3:
                        assert same(a, b), k
    torch.cuda.current_stream().wait_stream(stream)

    # Exercise the decoder through the call to attention.
    class AtAttention(Exception):
        pass

    class Fallback(Exception):
        pass

    def capture(positions, y, ignored):
        assert same(y, baseline[3])
        raise AtAttention

    def ordinary(*args, **kwargs):
        raise Fallback

    layer.attn = capture
    layer.mhc = Record(pre=ordinary)
    positions = torch.arange(len(ids), device="cuda")
    for args, expected in (
        ({"first_mix": (ids, meta)}, AtAttention),
        ({}, Fallback),
        ({"first_mix": (ids, meta), "layer_idx": 1}, Fallback),
        ({"first_mix": (ids, meta), "pre_mix": baseline[4]}, Fallback),
        ({"first_mix": (ids, meta), "aux_out": x}, Fallback),
    ):
        try:
            DeepseekV4DecoderLayer.forward(layer, x, positions, ids, **args)
        except expected:
            continue
        raise AssertionError("Unexpected decoder dispatch")
    print(json.dumps({"decoder": "pass", "padding": "pass", "graphs": "pass",
                      "rows": len(rows), "bytes": meta.nbytes}))


if __name__ == "__main__":
    main()
