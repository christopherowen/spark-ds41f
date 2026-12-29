#!/bin/bash
cd ~/know-the-next-step
while pgrep -f "bash queue15.sh" > /dev/null; do sleep 15; done
export WINDOW=2 HELD=0
WORKERS=7 SLOTS=5869 bash go.sh w-verdict verdict 1 4 verdict-4.txt
WORKERS=7 SLOTS=5869 bash go.sh w-layers layers 1 4 layers-4.txt
