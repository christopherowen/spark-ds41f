R=$HOME/kernel-limits/results/s3
for p in $(pgrep -f "^bash /home/admin/kernel-limits/last.sh$"); do kill $p; done; pkill -f "^sleep (170|300|420)$"; docker stop -t 2 kernel-limits >/dev/null 2>&1; sleep 1
echo "$(date -u +%T) real-weight runs before this line failed: the snapshot's links were not mounted" >> $R/session.log
rm -f $R/expert-routes-real-* $R/expert-tiers-real-*
cd ~/kernel-limits/src; git pull -q --ff-only; git log --oneline -1
nohup setsid bash ~/kernel-limits/last.sh > ~/kernel-limits/last.out 2>&1 < /dev/null &
sleep 95; grep -vE "TileLang|USDT" $R/expert-routes-real-1.txt | cut -c1-200 | tail -30; date -u +%T
