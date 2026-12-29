#!/usr/bin/env bash
# unit.sh END(HHMM), on the node.   own unit tests beside others: cores 0-4, 12 GiB, stops itself at END and below 32 GiB available
set -uo pipefail
end=$(date -u -d "${1:0:2}:${1:2:2}" +%s); left() { echo $(( end - $(date +%s) )); }
say() { echo "$(date -u +%T) $*"; }
W=~/long-last-chunk; mkdir -p $W; R=$W/repo
[[ -d $R ]] || git clone -q --reference ~/projects/spark-ds41f -b exp/2026-12-29-long-last-chunk https://github.com/christopherowen/spark-ds41f.git $R || exit 1
cd $R && git fetch -q origin exp/2026-12-29-long-last-chunk exp/2026-12-29-read-ahead-in-attention-for-candidate-91 exp/2026-12-29-read-ahead-and-dispatch && git checkout -q --detach origin/exp/2026-12-29-read-ahead-in-attention-for-candidate-91 || exit 1
say "$(git log -1 --format='%h %s'), $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GiB available"
run() { # NAME COMMIT files...
    local name=$1; shift; (( $(left) > 60 )) || { say "no time for $name"; return; }
    CPUS=0-4 MEMORY=12g KEEP_FREE=32 bash experiments/2026-12-29-proven-for-candidate-91/unit.sh $W/unit/$name "$@" > $W/unit-$name.txt 2>&1 & local p=$!
    while kill -0 $p 2> /dev/null; do (( $(left) > 5 )) || { say "time is over, stopping $name"; docker logs proven-unit-$p > $W/unit-$name-cut.txt 2>&1; docker rm -fv proven-unit-$p > /dev/null 2>&1; kill $p 2> /dev/null; break; }; sleep 1; done
    wait $p; say "$name: exit $?"; tail -25 $W/unit-$name.txt | cut -c1-220
}
# The kernels that another checkout on this node has compiled (its owner agreed); only read there.
warm=~/proven-tests/repo/cache/unit-work/tilelang mine=cache/unit-work/tilelang
if [[ ! -e $W/warm ]]; then mkdir -p cache/unit-work; [[ ! -e $mine ]] || mv $mine cache/unit-work/tilelang-cold; cp -r $warm $mine && touch $W/warm; say "kernels copied: $(du -sh $mine | cut -f1)"; fi
mv $W/unit $W/unit-first 2> /dev/null; mkdir -p $W/unit
run six-experts HEAD @experts
run six-rest HEAD tests/kernels/moe/test_copied_text.py tests/test_prompt_memory.py tests/test_cluster_features.py
run dispatch-experts origin/exp/2026-12-29-read-ahead-and-dispatch @experts
say "DONE, my containers left: $(docker ps -aq --filter name=proven-unit | wc -l) (all of this name)"
