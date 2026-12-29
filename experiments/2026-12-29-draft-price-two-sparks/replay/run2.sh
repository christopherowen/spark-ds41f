O=/tmp/draft-price-replay/out-2; export PAR=22,0.052,0.4,0.2; M="./py two/budget/tp2.py 9 3 $O"
$M group8 today "today, no cap" "today, cap 0.15" "today, cap 0.35" "today, cap 0.5" "today, 0.06" "today, 0.15" "flat 0.05" "flat 0.08" "flat 0.1" "flat 0.15" "cut 0.2" "cut 0.3" "cut 0.4" "cut 0.5"
$M group4 today "today, no cap" "today, cap 0.15" "today, cap 0.35" "today, cap 0.5" "today, 0.06" "today, 0.15" "flat 0.05" "flat 0.08" "flat 0.1" "flat 0.15" "cut 0.2" "cut 0.3" "cut 0.4" "cut 0.5"
$M group1 today "today, 0.08" "today, 0.12" "today, 0.15" "flat 0.08" "flat 0.1" "flat 0.125" "flat 0.15"
$M group2 today "today, no cap" "today, cap 0.35" "flat 0.08" "flat 0.1" "flat 0.15" "cut 0.3" "cut 0.4"
$M pure2 today "today, no cap" "flat 0.05" "flat 0.08" "flat 0.1" "flat 0.15"
echo ALL DONE
