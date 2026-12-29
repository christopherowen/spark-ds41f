#!/usr/bin/env bash
# window.sh COMMIT [END]: the whole window, on dgx1, for dgx1 and dgx2; about 18 minutes a boot. COMMIT is this branch's, END is UTC, 2026-12-29T07:30:00Z if not
# given. Copy it to dgx1 first: it makes the checkout. Both nodes' ~/spark-hold.json must name $holder, and no container may run on either.
# Image, checkouts, unit tests on both nodes, then the boots, each only if it still fits; ARMS picks others or another order. The first failure ends it.
# Starts nothing at the end. Results: ~/two-spark-out on dgx1.
set -uo pipefail
holder="one-spark work: two-spark-window" base=5a3b86bea1e proven=537981faad1 image=spark-ds41f:exp-candidate-91-r15-locked
commit=$1 end=$(date -d "${2:-2026-12-29T07:30:00Z}" +%s) out=~/two-spark-out own=~/projects/two-spark-window here=experiments/2026-12-29-two-spark-window
peer=swank@dgx2-internal  # the direct link; the engine's own commands take the addresses of the node map
far() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$peer" "$@"; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
left() { echo $(( (end - $(date +%s)) / 60 )); }
ours='test "$(python3 -c "import json, os; print(json.load(open(os.path.expanduser(\"~/spark-hold.json\")))[\"holder\"].removeprefix(\"spark-lab: \"))" 2>/dev/null)" = "'$holder'"'
free='test -z "$(docker ps -q)" && test -z "$(docker ps -aq --filter name=^spark-ds41f-two-spark-window\$)" && test $(getconf PAGESIZE) = 65536 && test $(df --output=avail -BG ~ | tail -1 | tr -dc 0-9) -gt 90'
both() { bash -c "$1" && far "$1"; }
[[ $(hostname) == dgx1 && $(far hostname) == dgx2 ]] || stop "this is not dgx1 with dgx2 beside it"
both "$ours" || stop "a hold does not name $holder"
both "sudo -n true" || stop "no sudo for the memory guard"
both "$free" || stop "a container runs or is left from before, or less than 90 GiB of a disk are free"
[[ ! -e $out ]] || stop "$out is there from before"
(( $(left) >= 60 )) || stop "60 minutes for the tests and a pair of boots do not fit"
mkdir "$out"; { date -u +%FT%TZ; echo "$commit"; sudo -n nvme smart-log /dev/nvme0; echo dgx2; far sudo -n nvme smart-log /dev/nvme0; } > "$out/nodes.txt" 2>&1

# The same build on both nodes. It is built on dgx2.
content="docker image inspect $image --format '{{json .RootFS}}{{json .Config}}' 2>/dev/null | sha256sum"
far "docker image inspect $image > /dev/null" || stop "dgx2 does not have $image"
[[ $(bash -c "$content") == $(far "$content") ]] || { echo "$(date -u +%T) copying $image to dgx1"; far docker save $image | docker load; }
[[ $(bash -c "$content") == $(far "$content") ]] || stop "$image is not the same on both nodes"

# The experts of 40 layers on both nodes and the Engram rows of two Sparks, so that no start writes them.
files='cd ~/projects/spark-ds41f/cache/ds41_expert_slots/8108c1f477ea07125394e8be834696f6f9b13cfe/tp2-rankN && find . -name "layer_*.bin" -size +3000M | wc -l; ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp2-rankN-*.packed | wc -l'
[[ $(bash -c "${files//rankN/rank0}" | tr '\n' ' ') == "40 2 " && $(far "${files//rankN/rank1}" | tr '\n' ' ') == "40 2 " ]] || stop "expert or Engram files of two Sparks are missing"

checkout="set -e; [ -d $own ] || git clone -q --filter=blob:none --no-checkout https://github.com/christopherowen/spark-ds41f.git $own; cd $own; git fetch -q origin
git checkout -q --detach $commit; mkdir -p cache/two-spark-kv cache/two-spark-engine; cp ~/projects/spark-ds41f/config/nodes-direct2.local.json config/nodes-two-spark-window.local.json; git status --porcelain; git rev-parse HEAD"
[[ $(bash -c "$checkout") == "$commit" && $(far "$checkout") == "$commit" ]] || stop "a checkout is not clean at $commit"
cd $own; cmp config/nodes-two-spark-window.local.json <(far cat $own/config/nodes-two-spark-window.local.json) || stop "the nodes have different node maps"

# The unit tests are of COMMIT's package, which only `all` and its parts run. BOOTS_FIRST=1: `base` and `proven` boot before them, and dgx2 leaves out the
# kernels' tests, which passed on this branch before its last change to the expert slots.
tests() {
    local parts="kernels window host"; [[ -z ${BOOTS_FIRST:-} ]] || parts="window host"
    echo "$(date -u +%T) unit tests"
    timeout 2400 $here/tests.sh "$out/tests-dgx1" $image pool fast memory < /dev/null & near=$!
    far "cd $own && timeout 2400 $here/tests.sh ~/two-spark-tests $image $parts"; other=$?
    wait $near; near=$?
    rsync -a --include='*.txt' --exclude='*' "$peer:two-spark-tests/" "$out/tests-dgx2/"
    (( near == 0 && other == 0 )) || stop "a unit test failed, see $out/tests-*: no boots"
    tested=1
}
tested=; [[ -n ${BOOTS_FIRST:-} ]] || tests

boots=()
# base-2 also sends the prompts of rising length at its end, four minutes. If time runs short the last arms fall away, never that test. ARMS can add no-plan-1.
if (( $(left) >= 122 )); then usual="base-1 base-2 proven-1 proven-2 all-1 all-2 base-3 no-pairs-1"; else usual="base-1 base-2 proven-1 proven-2"; fi
echo "$(date -u +%T) boots: ${ARMS:=$usual}"
queue=($ARMS)
while (( ${#queue[@]} )); do
    name=${queue[0]} queue=("${queue[@]:1}")
    [[ -e $out/stop ]] && stop "told to stop"
    (( $(left) >= 23 + ($([[ $name == base-2 ]] && echo 4 || echo 0)) )) || { echo "$(date -u +%T) no time left for $name"; break; }
    both "$ours" || stop "a hold has changed"
    case ${name%-*} in base) engine=$base;; proven) engine=$proven;; *) engine=$commit; [[ -n $tested ]] || tests;; esac
    [[ $name == base-2 ]] && rising=1 || rising=
    RISING=$rising $here/arm.sh "$name" "$engine" "$out" < /dev/null || stop "$name did not finish, see $out/$name"
    boots+=("$name")
    # The third boot of base matters more than the one without pairs only if the first two are apart.
    if [[ $name == base-2 && " ${boots[*]} " == *" base-1 "* ]]; then
        python3 $here/apart.py "$out" base-1 base-2 || { rest="${queue[*]}"; queue=(${rest/base-3 no-pairs-1/no-pairs-1 base-3}); }
        echo "$(date -u +%T) then: ${queue[*]}"
    fi
    python3 $here/compare.py "$out" $(printf '%s\n' "${boots[@]}" | grep ^base) $(printf '%s\n' "${boots[@]}" | grep -v ^base) > "$out/compare.txt"  # after every boot: the window can end early
done
cat "$out/compare.txt"
both 'test -z "$(docker ps -q)"' || echo "a container still runs"
echo "WINDOW DONE $(date -u +%T), $(left) minutes before the end"
