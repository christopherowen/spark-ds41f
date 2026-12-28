"""late_imports.py ENGINE_LOG: what a server started with PYTHONPROFILEIMPORTTIME=1 imported after it was ready, from `docker logs --timestamps`."""
import re, sys
from datetime import datetime

lines = open(sys.argv[1], errors="replace").read().splitlines()
ready = next(i for i, line in enumerate(lines) if "Application startup complete" in line)
at = lambda line: datetime.fromisoformat(line[:26])
total, shown = 0, 0
for line in lines[ready:]:
    if m := re.search(r"import time:\s+(\d+) \|\s+(\d+) \|(\s+)(\S+)", line):
        total += int(m[1])
        shown += 1
        print(f"{(at(line) - at(lines[ready])).total_seconds():9.3f} s  {int(m[1]) / 1000:8.2f} ms itself {int(m[2]) / 1000:8.2f} with what it imports  {m[3][1:]}{m[4]}")
print(f"{shown} modules after the server was ready, {total / 1000:.1f} ms; {sum('import time:' in line for line in lines[:ready])} before")
