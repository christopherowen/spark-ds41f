"""usage: same.py REFERENCE.json CLIENT.json   Are the answers of a boot those of the reference? Exit 1 if one of the normal
model differs or is missing. The low-latency model (group lite) is only counted: its answers change from boot to boot without any change."""
import json, sys
from collections import defaultdict


def answers(path):
    found = defaultdict(list)
    for group in json.load(open(path))["groups"]:
        found[group["name"]] += [(r["prompt"], r["out"], r["sha"]) for r in group["requests"]]
    return found


reference, boot = map(answers, sys.argv[1:3])
other = [f"{name}[{i}]" for name, rows in boot.items() for i, row in enumerate(rows)
         if i >= len(reference[name]) or reference[name][i] != row]
normal = [name for name in other if not name.startswith("lite")]
total = sum(len(rows) for name, rows in boot.items() if name != "lite")
print(f"{total - len(normal)} of {total} answers the same, different: {', '.join(normal) or 'none'}; "
      f"lite: {len(boot['lite']) - (len(other) - len(normal))} of {len(boot['lite'])} the same")
sys.exit(bool(normal))
