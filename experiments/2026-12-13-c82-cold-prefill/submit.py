"""Bind the integrated TP4 native host loop for isolated comparisons."""
import sys


def compile_band(plan):
    fn, args, opts = plan.kernels()["stripe_128"]
    assert args == (5120, 576, 1, False, 64)
    assert opts["stripe_width"] == 128
    return fn(*args, **opts, submit_columns=1280)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        assert [b + s*128 + c for b in range(0, 5120, 1280)
                for s in range(10) for c in range(128)] == list(range(5120))
        print("Column schedule checked")
    elif sys.argv[1:] == ["lower"]:
        from check_native import check
        check()
    else:
        raise SystemExit("use check or lower")
