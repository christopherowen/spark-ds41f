#!/bin/bash
cd ~/know-the-next-step
while bash q.sh | grep -q "^first " || pgrep -u $USER -f "venv/bin/python other.p[y]" > /dev/null; do sleep 3; done
export WORKERS=11 WINDOW=2 HELD=0
bash go.sh w-stay stay 1 1 stay-proven-1.txt
bash go.sh w-stay stay 1 4 stay-proven-4.txt
SLOTS=5869 bash go.sh w-row-5869 layers 1 4 layers-4.txt
