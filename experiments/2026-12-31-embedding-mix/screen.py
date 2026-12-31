"""Check the first layer against FP64 and time both paths on Flash-1214."""

import hashlib
import json
import statistics
import sys
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open


def nearest(x):
    """Round finite normal doubles to BF16, avoiding a possible FP32 double rounding."""
    bits = x.contiguous().view(torch.int64)
    u = bits & 0x7fffffffffffffff
    exponent = (u >> 52) - 1023
    if not ((x == 0) | ((exponent >= -126) & (exponent < 127))).all():
        raise ValueError("Out of range for this reference")
    fraction = u & ((1 << 52) - 1)
    fraction = (fraction + (1 << 44) - 1 + ((fraction >> 45) & 1)) >> 45
    mag = torch.where(x == 0, 0, ((exponent + 127) << 7) + fraction)
    return (((bits >> 63) & 32768) | mag).short().view(torch.bfloat16)


def main():
    from vllm.v1.worker.workspace import init_workspace_manager
    from spark_ds41.tilelang import mhc
    from spark_ds41.tilelang.embedding_mix import build_table, entry

    device = torch.device("cuda:0")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    init_workspace_manager(device)
    with safe_open(sys.argv[1], framework="pt", device="cpu") as f:
        rows = f.get_tensor("embed.weight").clone().to(device)
    with safe_open(sys.argv[2], framework="pt", device="cpu") as f:
        def read(name):
            return f.get_tensor("layers.0." + name).clone().to(device)

        fn, base, scale, norm = map(read, (
            "hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn_norm.weight"
        ))
    cfg = SimpleNamespace(
        hidden_size=5120, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        rms_norm_eps=1e-20,
    )
    op = mhc.TileLangMHC(cfg)
    broadcast = fn.view(24, 4, 5120).sum(1)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start = time.monotonic()
    meta = build_table(lambda ids: rows[ids], len(rows), fn, scale, base)
    torch.cuda.synchronize()
    result = {
        "build_seconds": time.monotonic() - start,
        "peak_table_build_bytes": torch.cuda.max_memory_allocated() - initial,
        "table_bytes": meta.nbytes,
        "sha256": hashlib.sha256(meta.cpu().numpy().tobytes()).hexdigest(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "timing_us": {},
    }
    bad = [0, 0, 0]
    for j in range(0, len(rows), 256):
        x = rows[j:j + 256]
        ids = torch.arange(j, j + len(x), device=device, dtype=torch.int32)
        r, post, mix, got, pre, cast = entry(ids, x, meta, norm)
        assert torch.equal(r, x[:, None, :].expand(-1, 4, -1))
        assert torch.equal(torch.cat((pre, post, mix.flatten(1)), 1), meta[ids.long(), :24])
        f = x.double()
        y = nearest(f * torch.rsqrt(f.square().mean(1, keepdim=True) + 1e-20) * norm.double())
        blocks = y.float().view(-1, 160, 32)
        raw = blocks.abs().amax(2).clamp_min(1e-4) * (1.0 / 448.0)
        sf = ((raw.view(torch.int32) - 1) >> 23) + 1
        codes = blocks * (((254 - sf) << 23).view(torch.float32).unsqueeze(2))
        ref = codes.to(torch.float8_e4m3fn).view(torch.uint8).flatten(1)
        bad[0] += int((got != y).sum())
        bad[1] += int((cast.values[:len(x)].view(torch.uint8) != ref).sum())
        bad[2] += int((cast.scales[:len(x)].view(torch.uint8) != sf.byte()).sum())
    result["values"] = rows.numel()
    result["differences_bf16_codes_scales"] = bad
    print(json.dumps(result), flush=True)
    assert not any(bad)

    def bench(run):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(5):
            out = run()
            mhc.wait_sinkhorn(device)
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 200

    for n in (1, 8, 32, 256, 512, 2048, 4656):
        ids = (torch.arange(n, device=device, dtype=torch.int32) * 741 + 17) % len(rows)
        x = rows[ids.long()]
        for write in (False, True):
            def normal():
                return op.pre(x, broadcast, scale, base, norm, None, write_bf16=write)

            def trial():
                return entry(ids, x, meta, norm, write_bf16=write)

            runs = [[], []]
            for i in range(14):
                for which in ((0, 1) if i % 2 == 0 else (1, 0)):
                    t = bench((normal, trial)[which])
                    if i >= 2:
                        runs[which].append(t)
            key = f"{n}-" + ("both" if write else "fp8")
            result["timing_us"][key] = dict(stock=runs[0], table=runs[1])
            print(key, *(statistics.median(v) for v in runs), flush=True)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
