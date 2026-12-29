#!/bin/bash
cd ~/know-the-next-step
while bash q.sh | grep -q "^pack"; do sleep 2; done
export WORKERS=12 WINDOW=2 HELD=0
bash go.sh w-pack pack 1 4 pack-4.txt
SLOTS=5869 bash go.sh w-row-5869 row 1 4 row-5869-4.txt
bash other.sh price other-price.txt
bash other.sh row other-row.txt
SLOTS=5869 bash go.sh w-row-5869 row 1 2 row-5869-2.txt
SLOTS=5869 bash go.sh w-row-5869 row 1 1 row-5869-1.txt
for m in 2 4; do SLOTS=10240 bash go.sh w-row-10240 row 1 $m row-10240-$m.txt; done
SLOTS=5869 JOIN=0 bash go.sh w-row-5869 row 1 4 row-together-5869-4.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 4 price-10240-4.txt
SLOTS=5869 bash go.sh w-price-5869 price 1 1 price-5869-1.txt
SLOTS=10240 bash go.sh w-price-10240 price 1 1 price-10240-1.txt
bash go.sh w-stay stay 1 1 stay-proven-1.txt
bash go.sh w-stay stay 1 4 stay-proven-4.txt
bash go.sh w-rate rate 1 1 rate-proven-1.txt
bash go.sh w-rate rate 1 4 rate-proven-4.txt
