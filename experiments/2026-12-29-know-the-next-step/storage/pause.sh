#!/bin/bash
# pause.sh STOP|CONT : my own replay of oracle.sh, by parent id
p=$(pgrep -u $USER -x bash -a | grep "oracle.sh" | grep -v pause | awk "{print \$1}"); for a in $p; do for b in $(pgrep -P $a); do echo $1 $b $(pgrep -P $b); kill -$1 $(pgrep -P $b) $b; done; done
