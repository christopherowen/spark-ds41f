#!/usr/bin/env python3
"""Write the loaders the arms mount over the image's: make_overlays.py <base commit> <output directory>
"today" is the image's loader and "layers" this branch's; both log where the layers lie at INFO. Both arms also mount
"worker", the image's worker mixin told that the driver has the memory saver. The switched Sparks do not have it, and
without it the engine takes its memory in 20 MiB segments instead of the one pool that the production nodes use."""
import subprocess
import sys
from pathlib import Path

LOADER = "packages/spark_ds41/spark_ds41/direct_io/direct_loader.py"
base, out = sys.argv[1], Path(sys.argv[2])
old = subprocess.run(["git", "show", f"{base}:{LOADER}"], check=True, capture_output=True, text=True).stdout
new = Path(LOADER).read_text()


def part(first: str, end: str) -> str:
    return new[new.index(first):new.index(end, new.index(first))]


def insert(text: str, before: str, added: str) -> str:
    assert text.count(before) == 1, before
    return text.replace(before, added + before)


def loud(text: str) -> str:
    text = text.replace("if not logger.isEnabledFor(logging.DEBUG) or not end > start > 0:", "if not end > start > 0:")
    where = text.index("[MiB from the start of the pool, MiB]")
    start = text.rindex("logger.debug(", 0, where)
    return text[:start] + "logger.info(" + text[start + len("logger.debug("):]


old = insert(old, "_HELD_SPONGE_STACK: list[", part("_LAYER_PREFIX = ", "_HELD_SPONGE_STACK: list["))
old = insert(old, "import time\nimport weakref", "import re\n")
old = insert(old, "def bind_weight_arena(", part("def _layer_prefix(", "def _split_into_layer_blocks(")
             + part("def layer_layout(", "def bind_weight_arena("))
old = insert(old, "        from spark_ds41.expert_slots import GlobalExpertSlotPool\n\n        active_pool",
             "        self._log_layer_layout(model)\n")
old = insert(old, "    @staticmethod\n    def _needs_values(entry):", part("    @staticmethod\n    def _log_layer_layout(", "    @staticmethod\n    def _needs_values("))
for arm, text in (("today", loud(old)), ("layers", loud(new))):
    compile(text, arm, "exec")
    (out / arm).mkdir(parents=True, exist_ok=True)
    (out / arm / "direct_loader.py").write_text(text)
mixin = subprocess.run(["git", "show", f"{base}:packages/spark_ds41/spark_ds41/worker/mixin.py"], check=True,
                       capture_output=True, text=True).stdout
answer = "        try:\n            if not uvm_module_dir.exists():\n                return None\n"
assert mixin.count(answer) == 1
(out / "worker").mkdir(exist_ok=True)
(out / "worker" / "mixin.py").write_text(mixin.replace(answer, "        return True  # this experiment: see make_overlays.py\n" + answer))
