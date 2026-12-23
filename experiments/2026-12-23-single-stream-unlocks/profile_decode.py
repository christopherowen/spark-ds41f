#!/usr/bin/env python3
"""The one-stream trace workload of experiments/2026-11-17-c1-floor-now, unchanged: a profile
job runs the script from its own experiment."""
import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "2026-11-17-c1-floor-now/profile_decode.py"),
    run_name="__main__",
)
