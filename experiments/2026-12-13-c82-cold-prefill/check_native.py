"""Check the launch count and ordering of the TP4 generated host function."""
from tiles import E, TOP, H, I, moe, torch
import tilelang
from tilelang import tvm


def check():
    p = moe.MoeExpertsV41Plan(E, TOP, H, I, swiglu_limit=10., idx_dtypes=(torch.int32,))
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_121a"})
    keys = ("submit_band",) if p._native else ("stripe_128", "fold_128")
    for key in keys:
        fn, args, opts = p.kernels()[key]
        with target, tvm.transform.PassContext(opt_level=3, config=fn.pass_configs):
            result = tilelang.lower(fn.get_tir(*args, **opts), target=target)
        host = str(result.host_mod)
        launches = [line.strip() for line in host.splitlines()
                    if 'T.call_packed("moe_grouped' in line or 'T.call_packed("combine_band' in line]
        assert len(launches) == (2 if p._native else 1), launches
        if p._native:
            assert host.count("range(10)") == 1
            descriptors = [line.strip() for line in host.splitlines()
                           if 'T.call_packed("__tvm_tensormap_create_tiled"' in line]
            print(key, "descriptor setup", descriptors)
            assert len(descriptors) == 1, [line for line in host.splitlines() if "tensormap" in line]
            assert host.index(descriptors[0]) < host.index("range(10)")
            assert "TileExpert" in launches[0] and "Pos" in launches[1]
        print(key, launches)


if __name__ == "__main__":
    check()
