#!/usr/bin/env bash
# dry.sh ROOT COMMIT CASE: window.sh and chunks.sh of COMMIT from the first to the last line on one machine without a GPU: two directories are the two nodes,
# and shim.py stands in for ssh, docker, the engine's start and stop, and what only the nodes have. Checkouts, clients, guards, samplers and comparisons are the
# real ones. Needs user namespaces, a free port 8000, about 3 GiB below ROOT, and GitHub for the checkouts. Starts nothing on a node.
# CASE: whole     all nine boots, then chunks.sh with too little memory in the boots of `all` (has to refuse), then with enough (four boots)
#       low       dgx2 falls below the guard's 2 GiB in the second boot: that boot has to fail and the window to stop
#       lowhead   the same on dgx1, in the first boot
#       noguard   dgx2 cannot start its guard: the first boot has to count as failed
#       badtest   a unit test fails: no boot
#       unlocked  dgx2's engine holds no locked host memory: the first boot has to count as failed
#       rising    dgx2 falls below 2 GiB in the prompts of rising length at the end of base-2: the engines end, the boot counts, and the window goes on
#       wrong     dgx2 runs another package than dgx1: the first boot has to count as failed
set -euo pipefail
if [[ -z ${DRY:-} ]]; then exec env DRY=1 unshare -rm "$0" "$@"; fi
root=$1 commit=$2; export DRY_ROOT=$root DRY_CASE=$3 NODE=dgx1; here=$(cd "$(dirname "$0")" && pwd); home=$HOME
[[ ! -e $root ]] || { echo "$root is there"; exit 1; }
mkdir -p "$root"/{shim,dgx1,dgx2}; cp "$here"/*.py "$root/shim/"
for c in ssh scp rsync docker sudo hostname getconf nvidia-smi nvme df; do printf '#!/bin/sh\nexec /usr/bin/python3 %s/shim/shim.py %s "$@"\n' "$root" $c > "$root/shim/$c"; chmod +x "$root/shim/$c"; done
for r in 0 1; do
    n=dgx$((r + 1)) h=$root/dgx$((r + 1))/home; mkdir -p "$h/one-spark-work" "$h/projects/spark-ds41f/config" "$root/$n"/{containers,images}
    [[ $r == 0 ]] && prefix="spark-lab: " || prefix=  # dgx1's hold has it
    echo "{\"holder\": \"${prefix}one-spark work: two-spark-window\"}" > "$h/spark-hold.json"; cp "$here/nodes.json" "$h/projects/spark-ds41f/config/nodes-direct2.local.json"
    e=$h/projects/spark-ds41f/cache/ds41_expert_slots/8108c1f477ea07125394e8be834696f6f9b13cfe/tp2-rank$r g=$h/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1; mkdir -p "$e" "$g"
    for i in $(seq 0 39); do truncate -s 3300M "$e/layer_$i.bin"; done; touch "$g"/{a,b}"-tp2-rank$r-x.packed"
    printf 'MemTotal:       127000000 kB\nMemFree:        118000000 kB\nMemAvailable:   123700000 kB\nSecPageTables:      44000 kB\n' > "$root/$n/meminfo"
done
echo one-build > "$root/dgx2/images/spark-ds41f:exp-candidate-91-r15-locked"
mount --bind "$root/dgx1/meminfo" /proc/meminfo; mount --bind "$root/dgx1/home" "$home"; export PATH=$root/shim:$PATH; cd ~
git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git "$root/scripts"; W=experiments/2026-12-29-two-spark-window
git -C "$root/scripts" show "$commit:$W/window.sh" > ~/one-spark-work/two-spark-window.sh
END=${DRY_END:-$(date -u -d '+240 min' +%FT%TZ)}
code=0; bash ~/one-spark-work/two-spark-window.sh "$commit" "$END" > ~/two-spark-window.txt 2>&1 < /dev/null || code=$?
grep -vE "^(one|four|eight|mix|short|chat|warm|again|longest|[0-9]+) " ~/two-spark-window.txt | cut -c1-230; echo "== window.sh exit $code"
[[ $DRY_CASE == whole ]] || exit 0
cd ~/projects/two-spark-window; keep=~/two-spark-out/all-2/peer.samples; cp $keep ~/keep
python3 -c 'import sys
rows = open(sys.argv[1]).read().splitlines(); i = len(rows) * 3 // 4; r = rows[i].split(); r[-1] = str(4600 * 1024) if r[0] != "gpu" else r[-1]; rows[i] = " ".join(r); open(sys.argv[1], "w").write("\n".join(rows) + "\n")' $keep
code=0; bash $W/chunks.sh "$END" 2>&1 < /dev/null || code=$?; echo "== chunks.sh with 4,600 MiB: exit $code"
mv ~/keep $keep
code=0; bash $W/chunks.sh "$END" > ~/two-spark-chunks.txt 2>&1 < /dev/null || code=$?
grep -vE "^(one|four|chat|warm|again|longest|[0-9]+) " ~/two-spark-chunks.txt | cut -c1-230; echo "== chunks.sh: exit $code"
