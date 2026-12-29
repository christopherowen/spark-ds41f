#!/bin/bash
cd ~/know-the-next-step
export WINDOW=2 HELD=0 WORKERS=5 SLOTS=5869
bash go.sh w-cut cut 1 4 cut-4.txt
bash go.sh w-cut cut 1 2 cut-2.txt
SLOTS=10240 bash go.sh w-cut cut 1 4 cut-10240-4.txt
