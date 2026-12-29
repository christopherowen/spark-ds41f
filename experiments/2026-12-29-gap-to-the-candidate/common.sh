# Shared by build.sh and run.sh. Everything lies in $W on the node; HOLD is a word that the holder in ~/spark-hold.json must contain.
W=${W:-$HOME/gap}; HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); OUT=$W/out LOGS=$W/logs; mkdir -p $OUT $LOGS
say() { echo "$(date -u +%T) $*" | tee -a $LOGS/progress.txt; }
stop() { say "STOPPED: $*"; exit 1; }
hold_is_ours() { [[ $(jq -r .holder ~/spark-hold.json 2> /dev/null) == *"${HOLD:?a word of the holder}"* ]] || stop "the hold of this node does not name $HOLD"; }
nothing_runs() { for _ in $(seq 30); do [[ -z $(docker ps -q) ]] && return; sleep 2; done; [[ -z $(docker ps -q) ]] || stop "a container runs here: $(docker ps --format '{{.Names}}' | xargs)"; }
free_mib() { awk '/MemAvailable/{print int($2 / 1024)}' /proc/meminfo; }
drive() { sudo -n nvme smart-log /dev/nvme0 2> /dev/null | grep -E "^temperature|Thermal|Warning Temp|Critical Comp" | tr -s ' \t' ' ' | xargs -d '\n' echo; }
drive_temp() { sudo -n nvme smart-log /dev/nvme0 -o json 2> /dev/null | jq '.temperature - 273'; }
