"""Repeat-and-compare test of the block-32 FP8 prefill GEMM (``mxfp8_gemm``) as an image
serves it, against the same kernel compiled with synchronous scale staging.

candidate-82's ``847d4b4d56f`` compiles ``mxfp8_gemm`` with
``TL_ENABLE_ASYNC_COPY=False``: in the warp-specialized prefill tiles the cp.async scale
staging could mix onto the TMA mbarriers across phase wraparounds. 1209 serves the tiles
without it. This test runs, at the deployment's prefill projection shapes and row
counts, the served kernel many times back to back and counts the runs, rows and
non-finite values that differ from the reference. Run it in each image:

    python3 -I gemm_repeat.py OUT.json [--repeats N] [--shapes a,b,...] [--rows r,...]

Same inputs, same arithmetic: the two kernels differ only in how scales reach shared
memory, so any difference is the race. Each kernel's generated CUDA is fingerprinted
(``tl::cp_async_gs`` scale copies) to show the two builds really differ. With
``--noise`` a side stream streams a 512 MiB buffer through memory beside every GEMM, to
vary the timing the race would need.
"""

import argparse
import json
import time

import tilelang
import tile_kernels
import torch

from spark_ds41.tilelang import gemm as G

DEVICE = "cuda"

# (name, N, K, layout): the TP4 prefill shapes of the block-32 FP8 projections.
SHAPES = {
    "qa_kv": (1792, 5120, "plain"),  # fused Q-A/KV, replicated in SP prefill: SWA records
    "q_b": (8192, 1280, "tiled"),  # Q-B, TP4
    "idx_q_b": (4096, 1280, "tiled"),  # indexer Q-B
    "wo_b": (5120, 2048, "tiled"),  # WO-B, TP4
    "wo_b_1024": (5120, 1024, "tiled"),
    "shared_up": (1152, 5120, "tiled"),  # shared expert gate/up, TP4
    "ctx_kv": (512, 5120, "split"),  # DSpark context KV (split-K shards)
    "main_proj": (1280, 15360, "tiled"),  # DSpark main projection, TP4
}


def gen(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)


def block32_weight(n, k, seed):
    g = gen(seed)
    weight = (torch.randn((n, k), generator=g, device=DEVICE) * 2).to(torch.float8_e4m3fn)
    exps = torch.randint(120, 125, (n // 32, k // 32), generator=g, device=DEVICE).to(torch.uint8)
    return weight, exps


def mxfp8(x):
    xq, sf = tile_kernels.quant.per_token_cast(
        x, "e4m3", 32, round_sf=True, use_packed_ue8m0=True
    )
    return xq, sf.contiguous().view(torch.uint8)


def cp_async_count(kernel):
    try:
        src = kernel.get_kernel_source()
    except Exception as exc:  # fingerprint only
        return f"unavailable: {exc!r}"
    return src.count("cp_async_gs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=300)
    ap.add_argument("--ref-repeats", type=int, default=30)
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--rows", default="65,1000,4096")
    ap.add_argument("--noise", action="store_true")
    args = ap.parse_args()
    noise_stream = torch.cuda.Stream() if args.noise else None
    noise_buf = (torch.ones(128 * 1024 * 1024, dtype=torch.float32, device=DEVICE)
                 if args.noise else None)

    def noise():
        if noise_stream is not None:
            with torch.cuda.stream(noise_stream):
                noise_buf.mul_(1.0)
    rows_list = [int(r) for r in args.rows.split(",")]
    fixed_jit = tilelang.jit(
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_ASYNC_COPY: False}
    )(G._mxfp8_gemm)
    report = {"device": torch.cuda.get_device_name(), "repeats": args.repeats, "noise": args.noise,
              "ref_repeats": args.ref_repeats, "results": []}
    for name in args.shapes.split(","):
        n, k, layout = SHAPES[name]
        if layout == "split":
            cfg = dict(G.SPLIT_FP8[(n, k)]["prefill"], shards=G.SPLIT_FP8[(n, k)]["shards"])
        else:
            cfg = dict(G.fp8_prefill_config(n, k))
            if layout == "tiled":
                cfg["tile_contiguous"] = True
        t0 = time.time()
        served = G.mxfp8_gemm(n, k, **cfg)
        fixed = fixed_jit(n, k, **cfg)
        compile_s = time.time() - t0
        weight, exps = block32_weight(n, k, 1)
        w = G.pack_weight_tiles(weight) if layout == "tiled" else weight
        weight_sf = G.pack_scale_words(exps)
        x = torch.randn((max(rows_list), k), generator=gen(2), device=DEVICE).bfloat16()
        xq, sf = mxfp8(x)
        words = sf.view(torch.uint32)
        entry = {"shape": name, "n": n, "k": k, "layout": layout, "config": {
                     key: (v if isinstance(v, (int, float, bool, str)) else str(v))
                     for key, v in cfg.items()},
                 "compile_s": round(compile_s, 1),
                 "cp_async": {"served": cp_async_count(served), "fixed": cp_async_count(fixed)},
                 "rows": []}
        for rows in rows_list:
            ref = torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE)
            fixed(xq[:rows], w, words[:rows], weight_sf, ref)
            torch.cuda.synchronize()
            out = torch.empty_like(ref)
            # Per run, on the device: rows that differ from the reference, and non-finite values.
            served_rows = torch.zeros(args.repeats, dtype=torch.int64, device=DEVICE)
            served_nan = torch.zeros(args.repeats, dtype=torch.int64, device=DEVICE)
            ref_rows = torch.zeros(args.ref_repeats, dtype=torch.int64, device=DEVICE)
            t0 = time.time()
            for i in range(args.repeats):
                noise()
                served(xq[:rows], w, words[:rows], weight_sf, out)
                ne = out.view(torch.int16) != ref.view(torch.int16)
                served_rows[i] = ne.any(dim=1).sum()
                served_nan[i] = (~torch.isfinite(out)).sum()
            for i in range(args.ref_repeats):
                fixed(xq[:rows], w, words[:rows], weight_sf, out)
                ref_rows[i] = (out.view(torch.int16) != ref.view(torch.int16)).any(dim=1).sum()
            torch.cuda.synchronize()
            run_s = time.time() - t0
            sr, sn, rr = served_rows.cpu(), served_nan.cpu(), ref_rows.cpu()
            item = {"rows": rows, "seconds": round(run_s, 2),
                    "served_runs_differing": int((sr > 0).sum()),
                    "served_rows_differing_total": int(sr.sum()),
                    "served_rows_differing_max": int(sr.max()),
                    "served_runs_nonfinite": int((sn > 0).sum()),
                    "served_nonfinite_total": int(sn.sum()),
                    "ref_runs_differing": int((rr > 0).sum()),
                    "ref_nonfinite": int((~torch.isfinite(ref)).sum())}
            if item["served_runs_differing"]:
                first = int(torch.nonzero(sr > 0)[0])
                item["first_differing_run"] = first
            entry["rows"].append(item)
            print(json.dumps({"shape": name, **item}), flush=True)
        report["results"].append(entry)
        print(json.dumps({"shape": name, "compile_s": entry["compile_s"],
                          "cp_async": entry["cp_async"]}), flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
