#!/usr/bin/env bash
# starts.sh PROFILE COUNT OUTDIR: on one Spark, COUNT starts of the engine with PROFILE of this folder, one line for each: how the start ended, what the diagnosis said, and four answers. About 2 minutes each.
# The node's ~/spark-hold.json must name $HOLDER.
set -uo pipefail
name=$1 count=$2 out=$(realpath -m "$3"); here=$(cd "$(dirname "$0")" && pwd); cd "$(git -C "$here" rev-parse --show-toplevel)" || exit 1
profile=${here#"$PWD/"}/$name.json; mkdir -p "$out"; cp "$profile" "$out/"
for k in $(seq "$count"); do
    grep -qF "${HOLDER:?}" ~/spark-hold.json && [ -z "$(docker ps -q)" ] && [ ! -e ~/spark-request.json ] || { echo "not held by $HOLDER, asked for, or a container runs"; exit 1; }
    for i in $(seq 90); do [ "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -gt $((108 * 1048576)) ] && break; sleep 2; done
    at=$(date -u +%T); bin/spark --cluster-config "$profile" cluster start --apply --change-shape --unqualified-shape > "$out/$name-$k.start" 2>&1; code=$?
    answers=-
    if [ $code = 0 ]; then
        answers=$(for q in "Name three rivers in France." "Write a haiku about rain." "What is 17 times 23?" "List the first ten primes."; do curl -s -m 60 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"$(curl -s http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')\",\"prompt\":\"$q\",\"max_tokens\":64,\"temperature\":0}" | python3 -c 'import hashlib,json,sys; print(hashlib.sha256(json.load(sys.stdin)["choices"][0]["text"].encode()).hexdigest()[:8], end=" ")' 2> /dev/null || echo -n "failed "; done)
        docker logs "$(docker ps --format '{{.Names}}' | head -1)" > "$out/$name-$k.log" 2>&1
    else
        cp "$(ls -td results/private/failed-starts/*/ | head -1)rank-0.log" "$out/$name-$k.log"
    fi
    echo "$at $name $k: start exit $code; $(grep -c 'written to since the copy' "$out/$name-$k.log") skipped, $(grep -c 'comparison, lost' "$out/$name-$k.log") lost; answers $answers; $(grep -hoE '(AssertionError|[A-Za-z]+Error: .{0,80}|Segmentation fault)' "$out/$name-$k.log" | sort | uniq -c | sort -rn | head -2 | tr '\n' ';')"
    bin/spark --cluster-config "$profile" cluster stop --apply --remove --parallel > "$out/$name-$k.stop" 2>&1
done
