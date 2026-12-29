#!/usr/bin/env bash
# start.sh NODE pair|limits   From the Mac: starts on-node.sh on NODE only if nobody holds NODE or dgx1, no request file is on either and no container runs on NODE.
set -uo pipefail
node=${1:?NODE} what=${2:?pair or limits}
for n in dgx1 $node; do
    got=$(ssh -n -o ConnectTimeout=8 $n '[ -e ~/spark-hold.json ] && echo "hold $(jq -r .holder ~/spark-hold.json)"; [ -e ~/spark-request.json ] && echo "request $(jq -r .who ~/spark-request.json)"; echo ok') || { echo "$n: no answer"; exit 1; }
    [[ $got == ok ]] || { echo "$n: $got"; exit 1; }
done
[[ -z $(ssh -n $node 'docker ps -q') ]] || { echo "$node: a container runs"; exit 1; }
scp -q "$(dirname "$0")/on-node.sh" $node:read-ahead-boots.sh && ssh -n $node "(setsid nohup bash ~/read-ahead-boots.sh $what > ~/read-ahead-$what.log 2>&1 < /dev/null &); sleep 6; cat ~/read-ahead-$what.log"
