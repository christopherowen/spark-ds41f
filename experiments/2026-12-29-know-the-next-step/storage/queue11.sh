#!/bin/bash
cd ~/know-the-next-step
while pgrep -u $USER -x bash -a | grep -q " queue10.sh$"; do sleep 5; done
export WORKERS=12 WINDOW=2 HELD=0
SLOTS=5640 bash go.sh w-row-5869 idlemean 1 1 idlemean-1.txt
SLOTS=5869 bash go.sh w-row-5869 layers 1 1 layers-1.txt
SLOTS=5869 bash go.sh w-row-5869 layers 1 4 layers-4.txt
