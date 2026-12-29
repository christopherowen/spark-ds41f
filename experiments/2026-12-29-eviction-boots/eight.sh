#!/usr/bin/env bash
# eight.sh OUTDIR HOLDER COMMIT END: the unit tests of both packages, the proof of each arm's code, the eight boots, a ninth if third.py asks
# for it, and both comparisons. start-eight.sh copies it out of the checkout and starts it; the checkout moves between commits.
# HOLDER is the exact `holder` of ~/spark-hold.json under which this may run. Stops at the first test, proof or boot that fails, but
# for one: if the memory guard ends one boot of `held`, the others go on, and the third boot of `held` follows.
set -uo pipefail
out=$1 holder=$2 commit=$3 end=$4
# The engine of each arm: acfd7e80c68, a2da0e417b6, 4de50690145 and de4215bc6aa, each with 16c1ccecd16 (an expert that was just read is not overwritten by a late move)
without=03bfb28891e with=b0af621d580 held=488b7fe83fe whole=fe768cd23e8
before=bc4ff9efae85169eebc58ad8fd832b440b91ece6 checks=1ffb8e50a8ee881273cedb28b9cc40b099ae166f  # the tests of held's package; the check of a start
here=experiments/2026-12-29-eviction-boots first=experiments/2026-12-28-draft-price-boots tools=experiments/2026-12-28-pair-counts-by-row
boots=(without-1 held-1 with-1 whole-1 whole-2 with-2 held-2 without-2)
cd ~/projects/draft-price || exit 1
ours() { [[ $(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/spark-hold.json")))["holder"])' 2>/dev/null) == "$holder" ]]; }
stop() { echo "STOP $(date -u +%T): $*"; exit 1; }
move() { git checkout -q --detach "$1" || stop "the checkout of $1"; }
same() { [[ $(git rev-parse HEAD:packages/spark_ds41) == $(git rev-parse "$1:packages/spark_ds41") ]] || stop "the checkout does not have the package of $1"; }
boot() {
    local arm=${1%-*} client=$first/client.py
    [[ $arm != held && $arm != whole ]] || client=$here/client.py
    ours || stop "the hold has changed"
    CHECK=$out/check CLIENT=$client $first/arm.sh "$1" "${!arm}" "$out" < /dev/null
}
ours || stop "the hold does not name $holder"
[[ -z $(docker ps -q) ]] || stop "a container runs on this node"
[[ $(getconf PAGESIZE) == 65536 ]] || stop "this node has other pages than the profile"
[[ -z $(docker ps -aq --filter name='^spark-ds41f-draft-price$') ]] || stop "a container spark-ds41f-draft-price is left from before"
docker image inspect spark-ds41f:exp-candidate-91-r12 > /dev/null 2>&1 || stop "the image spark-ds41f:exp-candidate-91-r12 is not on this node"
(( $(ls ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1/*-tp1-rank0-*.packed 2>/dev/null | wc -l) >= 2 )) || stop "one Spark's Engram rows are missing"
(( $(df --output=avail -BG . | tail -1 | tr -dc 0-9) > 56 )) || stop "less than 56 GiB of the disk are free"
trap 'sudo -n rm -rf cache/draft-price cache/draft-price-kv' EXIT

move "$commit"; $tools/setup.sh $without $with $held $whole || stop "setup"
git cat-file -e "$checks^{commit}" 2>/dev/null || git fetch -q --depth 1 origin "$checks" || stop "the check of a start"
mkdir -p "$out/check" && git archive "$checks" spark_ds41f scripts config | tar -x -C "$out/check" || stop "the check of a start"
python3 $here/prove.py "$out/check" without=$first/without.json=$without with=$first/with.json=$with held=$first/held.json=$held whole=$first/held.json=$whole \
    2>&1 | tee "$out/proof.txt" || stop "an arm does not run the commit it is named after, see $out/proof.txt"
move $before; same $held; $tools/tests.sh "$out/tests-held" < /dev/null || stop "a unit test of held's package failed, see $out/tests-held: no boots"
move "$commit"; same $whole; $tools/tests.sh "$out/tests-whole" < /dev/null || stop "a unit test of whole's package failed, see $out/tests-whole: no boots"

ended=0
for name in "${boots[@]}"; do
    boot "$name" && continue
    [[ $name == held-* ]] && grep -q "guard: killed" "$out/$name/summary.txt" && (( ++ended == 1 )) || stop "$name"
    echo "$name: ended by the memory guard; the other boots go on"
done
python3 $here/third.py "$out" held 2>&1 | tee "$out/third.txt"; code=${PIPESTATUS[0]}
case $code in
    0) if (( $(date -d "$end" +%s) - $(date +%s) >= 25 * 60 )); then boot held-3 || stop held-3; boots+=(held-3); else echo "held-3 does not fit before $end"; fi ;;
    3) ;;
    *) stop "third.py failed" ;;
esac
done_=(); for name in "${boots[@]}"; do [[ $(tail -1 "$out/$name/client.txt" 2>/dev/null) == ok ]] && done_+=("$name"); done
of() { printf "%s\n" "${done_[@]}" | grep -E "^($1)-" | sort; }
# The first comparison, with the groups that all its arms have: the client of held has two more at its end.
for name in $(of "without|with|held"); do
    mkdir -p "$out/first/$name"
    python3 -c 'import json, sys
d = json.load(open(sys.argv[1])); d["groups"] = [g for g in d["groups"] if g["name"] not in ("copy-eight", "beside")]; json.dump(d, open(sys.argv[2], "w"))' "$out/$name/client.json" "$out/first/$name/client.json"
done
python3 $tools/compare.py "$out/first" $(of without) $(of with) $(of held) | tee "$out/compare.txt"
python3 $tools/compare.py "$out/first" $(of with) $(of held) | tee "$out/compare-held.txt"
python3 $first/check.py "$out/first" $(of without) $(of with) $(of held) | tee "$out/check.txt"
# The second.
python3 $tools/compare.py "$out" $(of held) $(of whole) | tee "$out/compare-whole.txt"
python3 $here/beside.py "$out" $(of held) $(of whole) | tee "$out/beside.txt"
echo "TURN DONE $(date -u +%T)"
