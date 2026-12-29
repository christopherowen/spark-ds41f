#!/usr/bin/env bash
# The lowest free memory of a start on every node, with what lies on the CPUs' lists then:
#   start_memory.sh OUTDIR "NODE ..." COMMAND...     COMMAND starts the engine and returns once it is ready, for example
#   start_memory.sh ~/start-memory "dgx1 dgx2 dgx3 dgx4" bin/spark --cluster-config PROFILE cluster start --apply --replace
# Run it on a machine that reaches every node with ssh. It writes nothing on the nodes and changes no setting there.
set -uo pipefail
out=$1 nodes=$2; shift 2
here=$(dirname "$(realpath "$0")"); mkdir -p "$out"
readers=()
trap 'kill "${readers[@]}" 2>/dev/null' EXIT
for node in $nodes; do
    ssh -o BatchMode=yes "$node" python3 - /dev/stdout 40 0.5 < "$here/watch.py" > "$out/$node.jsonl" & readers+=($!)
done
sleep 3
for node in $nodes; do [[ -s $out/$node.jsonl ]] || { echo "no reading from $node"; exit 1; }; done
"$@"; code=$?
sleep 5
kill "${readers[@]}" 2>/dev/null
echo "start: exit $code"
for node in $nodes; do python3 "$here/lowest.py" "$out/$node.jsonl"; done
exit $code
