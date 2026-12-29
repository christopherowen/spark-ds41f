#!/usr/bin/env bash
# same_as.sh CANDIDATE KNOWN   Does CANDIDATE run on one Spark what KNOWN ran? Compares the package, tp1.json with everything it extends, and the lock of the other trees. Run in a checkout of the repository.
c=${1:?} k=${2:?}; git fetch -q origin; p=experiments/2026-12-27-candidate-91
for part in packages/spark_ds41/spark_ds41 spark_ds41f scripts config/cluster.json releases/spark-ds41f-1221 $p/upstreams.lock.json; do d=$(git diff --name-only $k $c -- $part | wc -l | tr -d ' '); echo "$part: $([[ $d == 0 ]] && echo the same || echo "$d files differ")"; done
for x in $k $c; do git show $x:$p/tp1.json | jq -S 'del(.set.container.image, .set.container.expected_labels, .notes)' > ${TMPDIR:-/tmp}/tp1-$x.json; done; diff ${TMPDIR:-/tmp}/tp1-$k.json ${TMPDIR:-/tmp}/tp1-$c.json && echo "tp1.json: the same but for image and labels"
diff <(git show $k:$p/tp1.json | jq -S .set.container) <(git show $c:$p/tp1.json | jq -S .set.container)
