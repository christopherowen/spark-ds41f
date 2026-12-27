#!/bin/bash
# Every run of the record, on a node, CPU only: run.sh DATA_DIR TRANSCRIPTS_DIR OUT_DIR
# VAL and TRAIN name the two token files of the transcripts. DATA_DIR holds recorded.jsonl and edits.jsonl from sets.py (made where the Git history is).
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
data=$(realpath "$1") transcripts=$(realpath "$2") out=$(realpath "$3")
T=/tok/tokenizer.json
py() {
  docker run --rm --network none --user "$(id -u):$(id -g)" --entrypoint python3 -w /code \
    -e PYTHONDONTWRITEBYTECODE=1 -e TOKENIZERS_PARALLELISM=false -e CUDA_VISIBLE_DEVICES= \
    -v "$code:/code:ro" -v "$data:/data" -v "$transcripts:/transcripts:ro" -v "$out:/out" \
    -v "$HOME/models/ds41-pack-tp4:/tok:ro" "${IMAGE:-spark-ds41f:1214}" "$@"
}
replay() { # name, data, options: a run and its two or three tables
  local name=$1 set=$2
  shift 2
  py replay.py "/data/$set.ids.jsonl" --tokenizer $T --out "/data/$name.jsonl" "$@"
  py report.py "/data/$name.jsonl" --json "/out/$name.json" > "$out/$name.txt"
}

py sets.py tokenize $T /data/recorded.jsonl /data/recorded.ids.jsonl
py sets.py tokenize $T /data/edits.jsonl /data/edits.ids.jsonl
py sets.py transcripts $T "/transcripts/$VAL" /data/held-out.ids.jsonl
py sets.py transcripts $T "/transcripts/$TRAIN" /data/tuning.ids.jsonl 0 40

for set in tuning held-out; do py fit.py $T /data/$set.ids.jsonl > "$out/baseline-$set.txt"; done
for shape in agentx ring; do py fit.py $T /data/recorded.ids.jsonl '{}' '{}' $shape > "$out/baseline-recorded-$shape.txt"; done
py sets.py rewrites /data/edits.ids.jsonl /data/rewrites.ids.jsonl
py fit.py $T /data/rewrites.ids.jsonl '{}' '{}' ring-five > "$out/baseline-rewrites.txt"
py chances.py $T /data/tuning.ids.jsonl > "$out/chances-tuning.txt"

for set in held-out recorded edits; do
  replay "$set" "$set" --seeds 3
  py report.py "/data/$set.jsonl" --clock "ms price" --json "/out/$set-engine-price.json" > "$out/$set-engine-price.txt"
done
replay tuning tuning --seeds 1
# A better and a worse DSpark, one that is lost at an edit and one that knows it.
for set in held-out edits; do
  replay "$set-dspark-better" "$set" --seeds 1 --shift 0.6
  replay "$set-dspark-worse" "$set" --seeds 1 --shift -0.6
  replay "$set-dspark-lost-at-edits" "$set" --seeds 1 --model '{"differ": 1.5}'
  replay "$set-dspark-knows-edits" "$set" --seeds 1 --model '{"differ": -1.5}'
  replay "$set-dspark-copies-less" "$set" --seeds 1 --model '{"agree4": 3.2, "agree8": 3.2, "agree16": 3.2}'
  replay "$set-dspark-copies-more" "$set" --seeds 1 --model '{"agree4": 5.0, "agree8": 6.0, "agree16": 6.0}'
  # One Spark: 15 copied drafts at most, every row reads experts from the drive.
  py replay.py "/data/$set.ids.jsonl" --tokenizer $T --out "/data/$set-one-spark.jsonl" --seeds 1 --shape one
  py report.py "/data/$set-one-spark.jsonl" --clock "ms one" --json "/out/$set-one-spark.json" > "$out/$set-one-spark.txt"
done
