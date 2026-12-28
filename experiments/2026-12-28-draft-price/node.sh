#!/usr/bin/env bash
# node.sh COMMIT [OUTDIR]: the whole turn on a node: checkout, unit tests, four boots, comparison. COMMIT is the head of exp/2026-12-28-draft-price.
# Run it from a copy of this folder, with the node's hold in your name. It neither writes the hold nor its heartbeat. It stops at the first test or boot that fails.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd) out=$(realpath -m "${2:-$HOME/draft-price/out}")
say() { echo "$(date -u +%T) $*" | tee -a "$out/node.log"; }
mkdir -p "$out"
image=spark-ds41f:exp-candidate-91-r10
docker image inspect "$image" > /dev/null 2>&1 || { say "the image $image is not on this node"; exit 1; }
[[ -z $(docker ps -q) ]] || { say "a container runs on this node"; exit 1; }
"$here/setup.sh" "$1" > "$out/setup.txt" 2>&1 || { say "setup failed, see setup.txt"; exit 1; }
cd ~/draft-price/repo || exit 1
E=experiments/2026-12-28-draft-price
$E/unit.sh a06dd4cce53 "$out/unit.txt" | tee -a "$out/node.log"
grep -q "^exit 0:" <(tail -1 "$out/node.log") || { say "unit tests failed, no boot made"; exit 1; }
for boot in 1-base 2-price 3-price 4-base; do
    say "boot $boot"
    $E/arm.sh $boot ${boot#*-} straight,four,mid,long "$out" > "$out/$boot.txt" 2>&1
    code=$?
    say "$(tail -1 "$out/$boot.txt")"
    [[ $code == 0 && -s $out/$boot/client.json ]] || { say "boot $boot failed ($code), stopped here"; exit 1; }
done
python3 experiments/2026-12-28-send-guesses-well/compare.py "$out" 1-base 4-base 2-price 3-price | tee "$out/compare.txt"
python3 $E/by_prompt.py "$out" 1-base 4-base 2-price 3-price | tee -a "$out/compare.txt"
say "done"
