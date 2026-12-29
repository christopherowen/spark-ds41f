#!/bin/bash
# after the running replay: own use counts, with the stack's rule and with the proven branch's
while pgrep -u $USER -f "gains.py depth none .*names victims" > /dev/null; do sleep 5; done
cd ~/know-the-next-step
for many in 4 2; do WINDOW=2 HELD=0 bash go.sh w-half-proven half 1 $many half-proven-$many.txt; bash go.sh w-half half 1 $many half-$many.txt; done
