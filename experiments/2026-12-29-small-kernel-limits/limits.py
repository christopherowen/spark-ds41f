"""Three small kernels with another number of blocks an SM, in trains of 500 us. A pytest plugin (`session.sh`).

The plugin of 2026-12-28-compiler-pragmas rebuilds each kernel with the setting and hands over the launches of the kernel tests, as on 28 December. New is the clock: that of
2026-12-28-kernel-limits-by-shape/tools/ab.py. A sample is a train of 500 us on up to 128 separate copies of the arguments (cold) or on one (warm), where the old one was 1 to 16
launches of 3 to 12 us and one step of the GPU's timer was 3 to 4% of it. The plain build is also timed against itself (`control`).
"""
import json, os, sys, tempfile

WANTED = {"mhc_post_collapse_norm_kernel": ["min 4"], "mhc_finalize_prefill_kernel": ["min 6", "min 8", "bounds none"], "engram_post_gate_blocked_kernel": ["min 3"]}

sys.path.insert(0, "/pragmas")
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump(WANTED, f)
os.environ["PAIRS_SETTINGS"] = f.name
import pairs  # noqa: E402

import ab  # noqa: E402


def measure(torch, plain, other, args, restore, reset):
    if not ab.buffers:
        ab.buffers.extend(torch.empty(size, dtype=torch.uint8, device="cuda") for size in (ab.FLUSH, 1 << 20))
    restore()
    sets = ab.copies(args, most=128)  # launches of 4 us need this many for 500 us
    launch = lambda which: lambda i: which.torch_function(*sets[i])
    for i in range(len(sets)):
        launch(plain)(i), launch(other)(i)
    timed = lambda which: {state: ab.pair(launch(plain), launch(which), len(sets), state, None, len(sets)) for state in ("cold", "warm")}
    return timed(other) | {"control": timed(plain)}


pairs.measure = measure
