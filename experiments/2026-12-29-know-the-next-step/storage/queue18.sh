#!/bin/bash
cd ~/know-the-next-step
export WINDOW=2 HELD=0
while pgrep -f "bash queue17.sh" > /dev/null; do sleep 10; done
WORKERS=7 SLOTS=5869 bash go.sh w-two two 1 1 two-1.txt
WORKERS=7 SLOTS=5869 bash go.sh w-two two 1 4 two-own-4.txt
WORKERS=7 SLOTS=10240 bash go.sh w-two two 1 1 two-10240-1.txt
WORKERS=7 SLOTS=10240 bash go.sh w-two two 1 4 two-own-10240-4.txt
WORKERS=7 SLOTS=5869 bash go.sh w-judge judge 1 1 judge-1.txt
