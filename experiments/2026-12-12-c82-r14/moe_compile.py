"""Exercise the four cold TP2 compile keys from #1395 without a thread fallback."""
import argparse
import pickle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["process", "thread", "direct", "roundtrip"])
    parser.add_argument("--cpu", action="store_true", help="explicit offline SM121 target")
    options = parser.parse_args()
    import tilelang
    from spark_ds41.tilelang.moe import _grouped_fp8_fp4_gemm as gemm
    from spark_ds41.tilelang.prepare import _prepare_misses_in_processes

    if options.cpu:
        gemm.target = {"kind": "cuda", "arch": "sm_121a"}
    calls = [
        (gemm, (n, k, topk, gather, 16),
         dict(block_N=128, num_stages=3, coded_scales=True, narrow_codes=narrow))
        for narrow in (False, True)
        for n, k, topk, gather in ((2304, 5120, 6, True), (5120, 1152, 1, False))
    ]
    if options.mode == "roundtrip":
        for fn, args, kwargs in calls:
            fn.initialize_jit_mode(*args, **kwargs)
            prim = fn.get_tir(*args, **kwargs)
            restored = pickle.loads(pickle.dumps(prim))
            if str(prim) != str(restored):
                raise ValueError(f"TIR changed for {args}, {kwargs}")
        print("4 TIR round trips")
        return
    if options.mode == "process":
        compiled = _prepare_misses_in_processes(calls, 1, None)
    elif options.mode == "thread":
        compiled = tilelang.prepare(calls, num_workers=1)
    else:
        compiled = [fn(*args, **kwargs) for fn, args, kwargs in calls]
    if compiled is None or len(compiled) != 4 or any(x is None for x in compiled):
        raise RuntimeError(f"incomplete {options.mode} compile")
    print(options.mode, "compiled", len(compiled))


if __name__ == "__main__":
    main()
