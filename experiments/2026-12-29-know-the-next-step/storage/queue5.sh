#!/bin/bash
cd ~/know-the-next-step
export WORKERS=11
bash go.sh w-sure sure 1 1 sure.txt
export WINDOW=2 HELD=0
bash go.sh w-meet meet 1 4 meet-proven-4.txt
SLOTS=5869 bash go.sh w-price-5869 price 1 4 price-5869-4.txt
SLOTS=5869 bash go.sh w-price-5869 price 1 1 price-5869-1.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 4 price-10240-4.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 1 price-10240-1.txt
bash go.sh w-rate rate 1 1 rate-proven-1.txt
bash go.sh w-rate rate 1 4 rate-proven-4.txt
