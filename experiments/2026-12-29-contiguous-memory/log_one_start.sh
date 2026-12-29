#!/bin/bash
# Log the free blocks four times a second through the start of somebody else's engine, then stop.
#   log_one_start.sh FOLDER FROM NAMES LINE DONE
# Waits until FROM (Unix time) without doing anything, then for LINE in the file NAMES (looks every 2 seconds), logs,
# and stops the logger as soon as the file DONE exists, or after 9 minutes. Gives up if LINE does not come in 40 minutes.
set -u
folder=$1 from=$2 names=$3 line=$4 done_file=$5
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$folder"
echo $$ > "$folder/watcher-pid"
sleep $(( from > $(date +%s) ? from - $(date +%s) : 0 ))
end=$(( $(date +%s) + 2400 ))
until grep -qsF "$line" "$names"; do
    [ "$(date +%s)" -lt $end ] || { echo "$(date -u +%FT%TZ) the line did not come"; exit 1; }
    sleep 2
done
echo "$(date -u +%FT%TZ) the start begins"
sudo -n python3 "$here/free_blocks_logger.py" "$folder" "$(id -un)" 0.15 0.25 &
sleep 1
end=$(( $(date +%s) + 540 ))
until [ -e "$done_file" ] || [ "$(date +%s)" -ge $end ]; do sleep 0.5; done
kill "$(cat "$folder/pid")"
wait
echo "$(date -u +%FT%TZ) stopped, $(wc -l < "$folder/free-blocks.jsonl") readings"
