#!/bin/bash
cd ~/know-the-next-step
export WINDOW=2 HELD=0
WORKERS=7 bash go.sh w-pack packed 1 1 packed-1.txt
WORKERS=7 bash go.sh w-pack packed 1 4 packed-4.txt
WORKERS=7 SLOTS=5869 bash go.sh w-two two 1 4 two-4.txt
