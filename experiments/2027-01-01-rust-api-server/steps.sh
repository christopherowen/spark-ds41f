#!/usr/bin/env bash
# steps.sh "STEP ..." OUTDIR URL: for serve.sh as MORE, which adds the URL. Steps, in the order given:
# answers (answers.py), varied (varied.py, ten minutes on two Sparks), full (full.sh), decode (the short prompts of speed.py), images (images.py), restored (restored.py, under a minute), bursts (bursts.py, five minutes on one Spark), pause (pause.py of ../2027-01-01-two-spark-lending, where decoding stands still after a long prompt, three minutes), heap (how much of the workers' ordinary memory is free but not given back: malloc_trim in each, with gdb).
here=$(cd "$(dirname "$0")" && pwd); cd "$here/../.." || exit 1; steps=$1 out=$2 url=$3
for step in $steps; do echo "--- $step $(date -u +%T)"; case $step in
    answers) python3 "$here/answers.py" ask "$url" "$out/answers.json" experiments/2026-09-25-vision/fixtures > "$out/answers.txt" 2>&1 ;;
    varied) python3 "$here/varied.py" "$url" packages "$out/varied.json" > "$out/varied.txt" 2>&1 ;;
    full) "$here/full.sh" "$out" "$url" ;;
    decode) SHORT=1 python3 "$here/speed.py" "$url" "$out/speed.json" docs 2>&1 | tee "$out/speed.txt"; (exit ${PIPESTATUS[0]}) ;;
    images) python3 "$here/images.py" "$url" ;;
    restored) python3 "$here/restored.py" "$url" ;;
    bursts) python3 "$here/bursts.py" docs "$url" ;;
    pause) python3 "$here/../2027-01-01-two-spark-lending/pause.py" "$url" ;;
    heap) nodes=$(hostname); [[ $(basename "$out") != tp2* ]] || nodes="dgx1 dgx2"
        for h in $nodes; do ssh -n -o BatchMode=yes "$h" 'own() { sudo -n awk "/^Pss_Anon/{print int(\$2/1024)}" /proc/$1/smaps_rollup; }; free() { awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo; }; a=$(free)
            for pid in $(pgrep VLLM); do b=$(own $pid); r=$(sudo -n timeout 40 gdb -p $pid -batch -ex "set sysroot /proc/$pid/root" -ex "call (int)malloc_trim(0)" 2>&1 | grep -E "^\\$|rror|No symbol" | tail -n 1 | cut -c1-90)
            echo "heap $(hostname) $(cat /proc/$pid/comm) $pid: $b MiB before, $(own $pid) after malloc_trim [$r]"; done; echo "heap $(hostname) available: $a MiB before, $(free) after"'; done ;;
esac || { echo "$step failed"; exit 1; }; done
