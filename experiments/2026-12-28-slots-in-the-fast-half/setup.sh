#!/usr/bin/env bash
# setup.sh [COMMIT ...]: in this checkout on the node, these commits (full names; r12 without one) and a node map that has only this node.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for commit in "${@:-df4128d1feb55ddf71567550b8c58b1b2a3bd20f}"; do
    git cat-file -e "$commit^{commit}" 2>/dev/null || git fetch -q --depth 1 origin "$commit"
done
python3 - "$HOME/projects/spark-ds41f/config" <<'P'
import glob, json, subprocess, sys
mine = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
for path in sorted(glob.glob(sys.argv[1] + "/nodes*.json"), key=lambda path: ("nodes-tp1." not in path, path)):
    nodes = json.load(open(path))
    for node in nodes.get("nodes", []):
        if node.get("management_ip") in mine:
            node.update(rank=0, head=True)
            node.pop("roce_peer_hcas", None)
            nodes["nodes"] = [node]
            json.dump(nodes, open("config/nodes-tp1.local.json", "w"), indent=2)
            print("node map from", path.rsplit("/", 1)[1]); sys.exit()
sys.exit("no node map names this node")
P
