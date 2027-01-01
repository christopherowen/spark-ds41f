"""usage: parent.py python|rust OPTIONS...   What the Python process that starts the engine holds when it has nothing left to do but wait. Runs `vllm serve OPTIONS` up to the point
where the engine would start, prints the memory and ends: no engine, no model. `rust`: the process that stays beside vllm-rs. Then, for the same process, what collecting and trimming gives back,
and what is left after it has replaced itself by another program (exec), which keeps the process id and so the engine as its child."""
import ctypes, gc, os, re, sys

kind = sys.argv[1]
os.environ["VLLM_USE_RUST_FRONTEND"] = "1" if kind == "rust" else "0"


def held():
    rows = dict(re.findall(r"(RssAnon|RssFile|Threads):\s+(\d+)", open("/proc/self/status").read()))
    return f"{int(rows['RssAnon']) / 1024:,.0f} MiB anonymous, {int(rows['RssFile']) / 1024:,.0f} file, {rows['Threads']} threads"


class Stop(BaseException):
    pass


def stop(*args, **kwargs):
    print(f"{kind}, when the engine would start: {held()}", flush=True)
    raise Stop


import vllm.entrypoints.cli.serve as serve
import vllm.v1.engine.utils as utils
print(f"{kind}, after the imports: {held()}", flush=True)
serve.launch_core_engines = utils.launch_core_engines = stop
import vllm.v1.engine.core_client as core_client
core_client.launch_core_engines = stop
from vllm.entrypoints.cli.main import main
sys.argv = ["vllm", "serve", *sys.argv[2:]]
try:
    main()
except Stop:
    pass
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
print(f"{kind}, collected and trimmed: {held()}", flush=True)
import sys as s
heavy = sorted((m for m in ("torch", "transformers", "numpy", "pandas", "scipy", "sklearn", "PIL", "cv2", "torchvision", "xgrammar", "fastapi", "openai", "mistral_common", "ray") if m in s.modules))
print("loaded:", ", ".join(heavy), f"({len(s.modules):,} modules)", flush=True)
os.execv("/bin/sh", ["/bin/sh", "-c", "grep RssAnon /proc/$$/status | sed 's/^/after exec: /'"])
