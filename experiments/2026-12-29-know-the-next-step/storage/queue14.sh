#!/bin/bash
cd ~/know-the-next-step
export WINDOW=2 HELD=0
WORKERS=7 SLOTS=5869 bash go.sh w-fade fade 1 4 fade-4.txt
WORKERS=7 SLOTS=5869 bash go.sh w-fade fade 1 2 fade-2.txt
WORKERS=7 SLOTS=5869 JOIN=0 bash go.sh w-fade fade 1 4 fade-together-4.txt
WORKERS=11 bash go.sh w-stay stay 1 1 stay-proven-1.txt
WORKERS=11 SLOTS=5869 bash go.sh w-row-5869 layers 1 4 layers-4.txt
