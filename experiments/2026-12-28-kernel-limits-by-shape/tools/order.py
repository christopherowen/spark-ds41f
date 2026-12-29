"""Which chained kernels read their inputs one after another? A pytest plugin (`run.sh OUT.txt order [PYTEST ARG...]`).

Every kernel that waits for the one before it is built a second time with `__restrict__` on its inputs and timed against itself on the launches of the
kernel tests. This is a probe and never a fix: the promise is not true of a chained kernel. A gain says that loads wait behind a barrier or a store that
they do not depend on, so reading them up front in the source will gain about as much, with ordinary loads.
The plugin of 2026-12-28-compiler-pragmas builds and compares; timing is ab.py's, with 4 blocks.
"""
import json, os, sys, tempfile

sys.path.insert(0, "/pragmas")
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump({"-": []}, f)
os.environ["PAIRS_SETTINGS"] = f.name
import pairs  # noqa: E402

import ab  # noqa: E402

LEAVE = ("roce", "oneshot", "ticket", "prefetch")  # wait for the network or hand out work through counters


class Every(dict):
    def __contains__(self, name):
        return not any(part in name for part in LEAVE)

    def __getitem__(self, name):
        return ["restrict inputs"]


pairs.WANTED = Every()
build_arms = pairs.arms


def arms(kernel):
    if id(kernel) not in pairs.builds and "cudaGridDependencySynchronize()" not in kernel.kernel_source:
        pairs.builds[id(kernel)] = None
    return build_arms(kernel)


def measure(torch, plain, other, args, restore, reset):
    if not ab.buffers:
        ab.buffers.append(torch.empty(ab.FLUSH, dtype=torch.uint8, device="cuda"))
    launch = lambda which: lambda i: which.torch_function(*args)
    restore()
    out = {state: ab.pair(launch(plain), launch(other), 1, state, None) for state in ("warm", "cold")}
    out["control"] = ab.pair(launch(plain), launch(plain), 1, "warm", None)
    return out


pairs.arms, pairs.measure = arms, measure
