#!/usr/bin/env bash
# Refresh the window heartbeat every minute until stop-beat exists or the hold is not ours.
cd "$(dirname "$0")"
while [ ! -e stop-beat ]; do
  WINDOW=$1 python3 beat.py || { echo "$(date -u +%FT%TZ) heartbeat refused (exit $?)"; exit; }
  sleep 60
done
