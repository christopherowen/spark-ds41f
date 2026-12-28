#!/usr/bin/env bash
# the projections before the tests; takes over from rest-steps.sh once plan-1m-b has ended
R=$HOME/kernel-limits/results/s3
while ! grep -q "plan-1m-b exit" $R/session.log; do sleep 1; done
for p in $(pgrep -f "^bash /home/admin/kernel-limits/(rest|rest-steps).sh$"); do kill $p 2>/dev/null; done
docker stop -t 2 kernel-limits > /dev/null 2>&1; sleep 2
echo "$(date -u +%T) rest2.sh takes over; the test start before this line did not finish" >> $R/session.log
cd ~/kernel-limits/src; git pull -q --ff-only; echo "$(date -u +%T) at $(git log --format=%h -1)" >> $R/session.log
{ sed -n '1,/^go() /p' ~/kernel-limits/last.sh; sed -n '/^  echo.*start \$name/,/session.log; }$/p' ~/kernel-limits/last.sh; } > ~/kernel-limits/rest2-steps.sh
cat >> ~/kernel-limits/rest2-steps.sh <<"X"
go gemm-rope 70 gemm_rows.py rope
go gemm-one 110 gemm_rows.py one
go gemm-four 110 gemm_rows.py four
X
sed -n '/^check() /,$p' ~/kernel-limits/rest-steps.sh >> ~/kernel-limits/rest2-steps.sh
bash -n ~/kernel-limits/rest2-steps.sh && bash ~/kernel-limits/rest2-steps.sh
