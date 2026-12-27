#!/usr/bin/env bash
# link.sh RATE SECONDS : on the head, limits kernel TCP on the fabric port to RATE (9500mbit, 2350mbit)
# or lifts the limit (open). RDMA does not pass through it. The limit goes away after SECONDS even if
# nobody lifts it.
set -euo pipefail
port=enp1s0f0np0
sudo -n pkill -f "gmw-link-[t]imer" 2>/dev/null || true
sudo -n tc qdisc del dev $port root 2>/dev/null || true  # back to the port's own mq
if [ "$1" != open ]; then
  sudo -n tc qdisc add dev $port root handle 1: htb default 1
  sudo -n tc class add dev $port parent 1: classid 1:1 htb rate "$1" ceil "$1" burst 128k cburst 128k quantum 60000
  sudo -n setsid -f bash -c ": gmw-link-timer; sleep $2; tc qdisc del dev $port root" > /dev/null 2>&1 < /dev/null
fi
tc class show dev $port | sed -n '/htb/p'
