"""usage: node_map.py NODES_DIRECT2 OUT   The site's map of two direct neighbours, without the field that r12 does not read.
Prints how to reach the second node."""
import json, sys

nodes = json.load(open(sys.argv[1]))
assert [(n["name"], n["rank"], n["head"]) for n in nodes["nodes"]] == [("dgx1", 0, True), ("dgx2", 1, False)], nodes["nodes"]
for node in nodes["nodes"]:
    node.pop("roce_gid_index", None)
json.dump(nodes, open(sys.argv[2], "w"), indent=1)
print(f'{nodes["ssh_user"]}@{nodes["nodes"][1]["management_ip"]}')
