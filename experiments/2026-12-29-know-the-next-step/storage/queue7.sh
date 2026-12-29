#!/bin/bash
cd ~/know-the-next-step
while bash q.sh | grep -q "^price"; do sleep 2; done
export WORKERS=12 WINDOW=2 HELD=0
bash go.sh w-pack pack 1 1 pack-1.txt
bash go.sh w-pack pack 1 4 pack-4.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 4 price-10240-4.txt
SLOTS=5869 bash go.sh w-price-5869 price 1 1 price-5869-1.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 1 price-10240-1.txt
bash go.sh w-stay stay 1 1 stay-proven-1.txt
bash go.sh w-stay stay 1 4 stay-proven-4.txt
bash go.sh w-rate rate 1 1 rate-proven-1.txt
bash go.sh w-rate rate 1 4 rate-proven-4.txt
