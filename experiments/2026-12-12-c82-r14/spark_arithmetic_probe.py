"""Two isolated TP4 arithmetic controls. Loaded only by the experiment mounts."""
import hashlib
import importlib.abc
import importlib.machinery
import linecache
import os
from pathlib import Path
import sys

ARMS = {
    "activation": (
        "spark_ds41.tilelang.moe",
        "f8b3fb007b477206c2006513265ab0636ae8235993463153c6d8a7e11aff337d",
        [
            ("const float val = (float)x_bf16;", "const float val = act;"),
            ("x[j] = T.cast(x_bf16[j], T.float32)", "x[j] = val"),
        ],
    ),
    "router": (
        "spark_ds41.tilelang.linear",
        "7f19bd179c04566267607bfd79460c8aed8bb73b41efb9109ff914502697258c",
        [
            ("layer.tilelang_split_rows = BF16_SPLIT_ROWS.get((n, k), DECODE_ROWS)",
             "layer.tilelang_split_rows = (0 if getattr(layer, 'tilelang_router', None) "
             "is not None else BF16_SPLIT_ROWS.get((n, k), DECODE_ROWS))\n"
             "        if getattr(layer, 'tilelang_router', None) is not None:\n"
             "            print('r14 router full gate', n, k, flush=True)"),
        ],
    ),
}


def source(path, arm):
    raw = Path(path).read_bytes()
    _, expected, edits = ARMS[arm]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise RuntimeError(f"unrecognized {arm} source")
    text = raw.decode()
    for before, after in edits:
        if text.count(before) != 1:
            raise RuntimeError(f"ambiguous {arm} control")
        text = text.replace(before, after)
    return text


class Control(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, arm):
        self.arm = arm
        self.module = ARMS[arm][0]

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.module:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            spec.loader = self
            return spec

    def exec_module(self, module):
        filename = module.__file__
        text = source(filename, self.arm)
        # TileLang also reads the Python source via inspect.getsource.
        linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
        exec(compile(text, filename, "exec"), module.__dict__)
        print("r14 active", self.arm, hashlib.sha256(text.encode()).hexdigest(), flush=True)


def install():
    arm = os.environ.get("SPARK_DS41F_R14_CONTROL")
    if arm and not any(isinstance(item, Control) for item in sys.meta_path):
        control = Control(arm)
        if control.module in sys.modules:
            raise RuntimeError("arithmetic control loaded too late")
        sys.meta_path.insert(0, control)


if __name__ == "__main__":
    for arm, (name, _, _) in ARMS.items():
        path = Path("packages/spark_ds41", *name.split(".")).with_suffix(".py")
        text = source(path, arm)
        compile(text, str(path), "exec")
        print(arm, hashlib.sha256(text.encode()).hexdigest())
