#!/usr/bin/env bash
# second-node.sh COMMIT   on spark-0014: waits until the hold file names this experiment, then boots all-d without, with, with
# and without the copy kernel, runs the replays that need the recording on that node, and puts everything back.
set -uo pipefail
commit=$1; H=~/spark-hold.json; ME="send-guesses-well (exp/2026-12-28-send-guesses-well)"; R=~/send-guesses-runs; W=~/read-ahead-runs
mine() { grep -qF "\"holder\": \"$ME\"" $H 2>/dev/null; }
until mine; do sleep 15; done
since=$(date -u +%FT%TZ)
beat() { while mine; do cat > $H.new <<J
{
  "holder": "$ME",
  "since": "$since",
  "expected_end": null,
  "heartbeat": "$(date -u +%FT%TZ)",
  "nodes": ["$(hostname)"],
  "rule": "timing one engine, then replays, on $(hostname) only: no other work here; ask in ~/spark-request.json"
}
J
mine && mv $H.new $H; sleep 60; done; }
beat & heart=$!
cd ~/projects/spark-ds41f; found=$(git rev-parse HEAD)
echo "$since holder; checkout was $found"; mkdir -p $R $W/checks $W/all
[[ -z $(git status --porcelain) ]] || { echo "the checkout is not clean: nothing done"; kill $heart; exit 1; }
git fetch -q origin exp/2026-12-28-send-guesses-well exp/2026-12-28-send-guesses-copy-kernel exp/2026-12-28-read-two-layers-ahead && git checkout -q --detach "$commit" || { kill $heart; exit 1; }
for a in "k-off-1 all-d" "k-on-1 all-d-kernel" "k-on-2 all-d-kernel" "k-off-2 all-d"; do
    mine || { echo "the node names somebody else"; break; }
    PROFILE=tp1-spark-0014.json bash experiments/2026-12-28-send-guesses-well/arm.sh $a straight,four,mid,long $R < /dev/null
done
python3 experiments/2026-12-28-send-guesses-well/compare.py $R k-off-1 k-off-2 k-on-1 k-on-2 | tee $R/kernel.txt

# the replays: no engine. X has the scripts of exp/2026-12-28-read-two-layers-ahead and its spark_ds41.
X=$W/x; rm -rf $X; mkdir -p $X/spark_ds41; B=origin/exp/2026-12-28-read-two-layers-ahead
git archive $B experiments/2026-12-28-read-two-layers-ahead experiments/2026-12-28-expert-half-life | tar -x --strip-components=1 -C $X
git archive $B:packages/spark_ds41/spark_ds41 | tar -x -C $X/spark_ds41
M=~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214; SNAP=/model/snapshots/$(ls $M/snapshots | head -1); A=/x/2026-12-28-read-two-layers-ahead
run() { local name=$1; shift; docker run --rm --name "$name" --gpus all --network none --memory 55g -v $X:/x:ro -v $W:/runs -v $M:/model:ro \
    -v $X/spark_ds41:/usr/local/lib/python3.14/dist-packages/spark_ds41:ro -e PYTHONDONTWRITEBYTECODE=1 -e XDG_CACHE_HOME=/tmp/c -w /runs/checks --entrypoint python3 spark-ds41f:exp-candidate-91-r7 "$@"; }
if mine; then
    until (( $(awk '/MemAvailable/{print $2}' /proc/meminfo) > 110 * 1048576 )); do sleep 2; done
    ( [[ -e $W/draft-price/natural.pkl ]] && run sg-rejected $A/rejected_experts.py /runs/draft-price /runs/checks/rejected.json > $W/checks/rejected.txt 2>&1
      run sg-first $A/first_layers.py /runs/analysis/guesses.pkl /runs/checks/first.json 10 > $W/checks/first.txt 2>&1 ) & side=$!
    run sg-fitted $A/fitted.py /runs/log-1.pkl /runs/log-1/client.json $SNAP /runs/checks/fitted.json > $W/checks/fitted.txt 2>&1
    run sg-all $A/guess.py /runs/log-1.pkl /runs/log-1/client.json $SNAP /runs/all all > $W/checks/guess-all.txt 2>&1
    wait $side
    run sg-learned $A/learned_from.py /runs/analysis/guesses.pkl /runs/checks/learned-absent.json 19 > $W/checks/learned-absent.txt 2>&1
    run sg-learned $A/learned_from.py /runs/all/guesses.pkl /runs/checks/learned-all.json 19 > $W/checks/learned-all.txt 2>&1
    run sg-online $A/online.py /runs/log-1.pkl /runs/log-1/client.json $SNAP /runs/checks/online.json > $W/checks/online.txt 2>&1
fi
git checkout -q --detach "$found"
docker run --rm --network none -v "$PWD/cache:/c" --entrypoint bash spark-ds41f:exp-candidate-91-r6 -c "rm -rf /c/send-guesses /c/send-guesses-kv"
kill $heart; sleep 1
if mine; then # the next one's name, if there is one; the file goes only if nobody is next
    if [[ -s ~/send-guesses-next ]]; then sed -i "s|\"holder\": \"[^\"]*\"|\"holder\": \"$(cat ~/send-guesses-next)\"|; s|\"heartbeat\": \"[^\"]*\"|\"heartbeat\": \"$(date -u +%FT%TZ)\"|" $H; else rm -f $H; fi
fi
echo "$(date -u +%FT%TZ) SECOND NODE DONE"
