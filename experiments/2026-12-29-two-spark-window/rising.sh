#!/usr/bin/env bash
# rising.sh OUTDIR: prompts of rising length against the running engine, on dgx1; both nodes' free memory after each. two_nodes.py is an unchanged copy of
# experiments/2026-12-29-memory-of-many-lengths/two_nodes.py at 4769f8a037d (exp/2026-12-29-memory-of-many-lengths), where its result belongs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) out=$(realpath "$1")
cd "$(git rev-parse --show-toplevel)/cache/two-spark-source"  # it takes its text from docs/
exec python3 "$here/two_nodes.py" http://127.0.0.1:8000 "$out/client.json" swank@dgx2-internal
