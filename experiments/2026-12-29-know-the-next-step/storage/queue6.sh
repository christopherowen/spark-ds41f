#!/bin/bash
cd ~/know-the-next-step
while bash q.sh | grep -q queue5.sh; do sleep 5; done
export WORKERS=11 WINDOW=2 HELD=0
bash go.sh w-stay stay 1 1 stay-proven-1.txt
bash go.sh w-stay stay 1 4 stay-proven-4.txt
