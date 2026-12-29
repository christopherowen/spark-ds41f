#!/bin/bash
cd ~/know-the-next-step
while [ ! -s floor-proven-4.txt ]; do sleep 3; done
for many in 1 4; do WINDOW=2 HELD=0 WORKERS=6 bash go.sh w-common common 1 $many common-proven-$many.txt; done
