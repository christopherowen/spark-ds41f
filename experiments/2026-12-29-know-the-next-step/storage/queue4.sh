#!/bin/bash
cd ~/know-the-next-step
while [ ! -s common-proven-1.txt ]; do sleep 3; done
for many in 4 1; do WINDOW=2 HELD=0 WORKERS=6 bash go.sh w-coming coming 1 $many coming-proven-$many.txt; done
