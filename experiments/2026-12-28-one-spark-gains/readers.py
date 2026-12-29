"""usage: readers.py FOLDER build     In the image: build both disk readers of the spark_ds41 in FOLDER, or find them built, and load them.
       readers.py FOLDER           In a serving engine's container: the readers its processes have loaded, with their ABI and the one FOLDER asks for."""
import glob, importlib.util, re, sys
from pathlib import Path



def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


package = Path(sys.argv[1])
if sys.argv[2:] == ["build"]:
    for folder in ("engram_rows", "expert_slots"):
        module = load(folder, package / folder / "_native.py").load()  # raises when the ABIs differ
        print(folder, "ABI", module.ABI_VERSION, module.__file__)
    sys.exit()

loaded = set()
for maps in glob.glob("/proc/[0-9]*/maps"):
    try:
        loaded |= set(re.findall(r"/\S*_reader\S*\.so", Path(maps).read_text()))
    except OSError:
        pass
for path in sorted(loaded):
    folder = "engram_rows" if "engram" in Path(path).name else "expert_slots"
    name = re.match(r"(\w+?)\.", Path(path).name)[1]
    wanted = re.search(r"^ABI_VERSION = (\d+)", (package / folder / "_native.py").read_text(), re.M)[1]
    print(folder, "ABI", load(name, path).ABI_VERSION, "wanted", wanted, path)
