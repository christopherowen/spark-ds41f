#!/bin/bash
cd ~/know-the-next-step
while bash q.sh | grep -q "^idle "; do sleep 3; done
export WORKERS=10 WINDOW=2 HELD=0
SLOTS=5640 bash go.sh w-row-5869 idlemean 1 1 idlemean-1.txt
SLOTS=5869 bash go.sh w-row-5869 row 1 2 row-5869-2.txt
SLOTS=5869 JOIN=0 bash go.sh w-row-5869 row 1 4 row-together-5869-4.txt
SLOTS=5869 bash go.sh w-row-5869 layers 1 1 layers-1.txt
SLOTS=5869 bash go.sh w-row-5869 layers 1 4 layers-4.txt
bash go.sh w-stay stay 1 1 stay-proven-1.txt
bash go.sh w-stay stay 1 4 stay-proven-4.txt
bash go.sh w-rate rate 1 1 rate-proven-1.txt
bash go.sh w-rate rate 1 4 rate-proven-4.txt
