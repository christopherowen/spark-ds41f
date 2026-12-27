#!/bin/bash
# boot.sh ARM: start an arm's profile (tp1-base, tp2-trace ...) from this node, with an empty conversation store.
cd ~/spark-lab/agents/temp0-repeatability/repo
exec bin/spark --cluster-config experiments/2026-12-27-temp0-repeatability/$1.json cluster start --replace --change-shape --unqualified-shape --empty-kv-cache --apply
