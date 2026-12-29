#!/bin/bash
cd ~/know-the-next-step
while pgrep -u $USER -f "bash half.sh" > /dev/null; do sleep 3; done
WINDOW=2 HELD=0 bash go.sh w-floor floor 1 4 floor-proven-4.txt
bash go.sh w-guard guard 1 1 guard.txt
