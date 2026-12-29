#!/usr/bin/env bash
# The whole window, on dgx1, from a folder with this script, setup.sh and node_map.py: window.sh COMMIT [FIX...]
# Both nodes must be free: no engine, and ~/spark-hold.json naming this work. ARMS picks other arms than the usual six.
# Results: ~/spark-lab/agents/two-spark-prompt-plan/out
set -euo pipefail
from=$(realpath "$(dirname "$0")")
R=~/spark-lab/agents/two-spark-prompt-plan; X=$R/repo/experiments/2026-12-28-two-spark-prompt-plan; out=$R/out; mkdir -p "$out"
far=$(python3 "$from/node_map.py" ~/projects/spark-ds41f/config/nodes-direct2.local.json "$out/nodes.json")
free='grep -q two-spark-prompt-plan ~/spark-hold.json && test -z "$(docker ps -q)"'
bash -c "$free" || { echo "this node is not ours, or a container runs here"; exit 1; }
ssh "$far" "$free" || { echo "the other node is not ours, or a container runs there"; exit 1; }
# Both ranks' expert files must be complete: 40 layers and the drafter's 3, all of a size.
files='cd ~/projects/spark-ds41f/cache/ds41_expert_slots/8108c1f477ea07125394e8be834696f6f9b13cfe/tp2-rank'
list=' && find . -name "*.bin" -printf "%f %s\n" | sort'
bash -c "${files}0$list" > "$out/experts-head.txt"; ssh "$far" "${files}1$list" > "$out/experts-peer.txt"
wc -l "$out"/experts-*.txt
python3 - "$out/experts-head.txt" "$out/experts-peer.txt" <<'P'
import sys
head, peer = (dict(l.split() for l in open(f)) for f in sys.argv[1:])
print("only on one node:", sorted(head.keys() ^ peer.keys()), " other size:", [n for n in head if n in peer and head[n] != peer[n]][:5])
short = [n for d in (head, peer) for n, size in d.items() if int(size) < 0.9 * max(int(s) for m, s in d.items() if m[:3] == n[:3])]
assert head.keys() == peer.keys() and len(head) >= 43 and not short, ("expert files are missing or short", short)
P
bash "$from/setup.sh" "$@" | tee "$out/setup-head.txt"
ssh "$far" bash -s -- "$@" < "$from/setup.sh" | tee "$out/setup-peer.txt"
cmp <(tail -2 "$out/setup-head.txt") <(tail -2 "$out/setup-peer.txt")
cd "$R/repo"
tests=tests/kernels/moe
PKG=r12 "$X/unit.sh" "$out/unit-r12.txt" $tests/test_expert_pool_prefill_plan.py -k hold_the_same | tail -8 || true
PKG=last "$X/unit.sh" "$out/unit.txt" $tests/test_expert_pool_prefill_plan.py $tests/test_tilelang_moe_column_strips.py
grep -q '^exit 0' "$out/unit.txt" || { echo "tests failed"; exit 1; }
"$X/all.sh" "$out" ${ARMS:-off-1 on-1 on-2 off-2 last-1 last-2} || true
"$X/compare.py" "$out" $(cd "$out" && for a in ${ARMS:-off-1 off-2 on-1 on-2 last-1 last-2}; do if [[ -s $a/client.json ]]; then echo "$a"; fi; done) | tee "$out/compare.txt"
