"""usage: node_map.py RING_MAP HEAD PEER OUT   The node map of two neighbours of the ring, HEAD as rank 0."""
import json, sys

ring, head, peer, out = sys.argv[1:]
nodes = json.load(open(ring))
by_name = {n["name"]: n for n in nodes["nodes"]}
pair = [by_name[head], by_name[peer]]
nodes["nodes"] = [
    dict(
        name=node["name"], rank=rank, head=rank == 0, management_ip=node["management_ip"],
        roce_peer_hcas={str(1 - rank): (hcas := node["roce_peer_hcas"][str(pair[1 - rank]["rank"])])},
        roce_subnets={h: node["roce_subnets"][h] for h in hcas},
    )
    for rank, node in enumerate(pair)
]
assert sorted(nodes["nodes"][0]["roce_subnets"].values()) == sorted(nodes["nodes"][1]["roce_subnets"].values())
json.dump(nodes, open(out, "w"), indent=1)
print(nodes["ssh_user"], [(n["name"], n["management_ip"], list(n["roce_subnets"])) for n in nodes["nodes"]])
