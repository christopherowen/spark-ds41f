"""Energy per token over a suite's measured windows.

A suite's child process notes when each measured window starts and ends (sonar.note_window);
the bench's own watch (bench.MemoryWatch) keeps timestamped power samples of every node. Mean
cluster power over a window divided by the token rate Sonar reports for it is energy per token.

Two scopes, never compared with each other:

- ``system``: the whole Spark (``sys_total`` of dgx-spark-power-control's ``dgx_spbm_power``
  hwmon device), read each second. Used when every node has the driver.
- ``gpu``: nvidia-smi's GPU power alone, from the watch's 15 s temperature query. It leaves out
  the CPU, memory, network and power supply, so it understates what a token costs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

SCOPES = {"system": "whole system", "gpu": "GPU only"}
# A node with fewer samples than this inside a step's windows gives no figure.
MIN_SAMPLES = 5


def read_windows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cluster_power(windows: list[dict], samples: dict[str, dict[str, list]], describe) -> dict:
    """Mean cluster watts inside ``windows``, in the widest scope every node has samples for."""
    fewest = 0
    for scope in SCOPES:
        nodes = {
            name: describe([watts for at, watts in kinds.get(scope, [])
                            if any(window["start"] <= at <= window["end"] for window in windows)])
            for name, kinds in samples.items()
        }
        least = min((node["n"] for node in nodes.values()), default=0)
        if least >= MIN_SAMPLES:
            watts = sum(node["mean"] for node in nodes.values())
            half = math.sqrt(sum(node["ci95"] ** 2 for node in nodes.values()))
            return {"scope": scope, "samples": least, "watts": round(watts, 1),
                    "watts_ci95_pct": round(100 * half / watts, 2) if watts else None,
                    "node_watts": {name: round(node["mean"], 1) for name, node in nodes.items()}}
        fewest = max(fewest, least)
    return {"scope": None, "samples": fewest}


def token_rate(step: dict, output: Path, windows: list[dict]) -> tuple[float, float]:
    """Tokens per second over the windows, and its 95% interval in percent."""
    if step["command"] == "prefill":
        seconds = sum(window["end"] - window["start"] for window in windows)
        return sum(window["prompt_tokens"] for window in windows) / seconds, 0.0
    rate = json.loads((output / step["output"]).read_text(encoding="utf-8"))["summary"]["output_tps"]
    return rate["mean"], rate.get("ci95_pct") or 0.0


def measure(output: Path, windows: list[dict], samples: dict[str, dict[str, list]], describe) -> dict:
    """Each load step's, and each prefill size's, power and energy per 1,000 tokens."""
    measured = {}
    for step in json.loads((output / "suite.json").read_text(encoding="utf-8")).get("steps", []):
        if step["exit"] != 0:  # failed, or other traffic ran during it
            continue
        points: dict[str, list[dict]] = {}
        for window in windows:
            if window["step"] == step["id"]:
                points.setdefault(f"{step['id']} {window['size']}" if "size" in window else step["id"], []).append(window)
        for point, inside in points.items():
            entry = measured[point] = {
                "tokens": "prompt" if step["command"] == "prefill" else "output",
                "seconds": round(sum(window["end"] - window["start"] for window in inside), 1),
                **cluster_power(inside, samples, describe),
            }
            rate, rate_ci95_pct = token_rate(step, output, inside)
            if entry["scope"] and rate:
                entry["joules_per_1k_tokens"] = round(1000 * entry["watts"] / rate, 2)
                entry["ci95_pct"] = round(math.hypot(entry["watts_ci95_pct"] or 0.0, rate_ci95_pct), 2)
    return measured


def lines(measured: dict, reference: dict | None = None) -> list[str]:
    """The energy of each point, beside the reference's where scope and node count agree."""
    out = []
    for point, entry in measured.items():
        if "joules_per_1k_tokens" not in entry:
            out.append(f"energy {point}: not measured ({entry['samples']} power samples a node in "
                       f"{entry['seconds']:g} s; needs {MIN_SAMPLES})")
            continue
        text = (f"energy {point}: {entry['joules_per_1k_tokens']:,.1f} J per 1,000 {entry['tokens']} tokens "
                f"±{entry['ci95_pct']:.1f}% at {entry['watts']:,.0f} W "
                f"({SCOPES[entry['scope']]}, {len(entry['node_watts'])} nodes)")
        other = (reference or {}).get(point) or {}
        if (other.get("joules_per_1k_tokens") and other["scope"] == entry["scope"]
                and len(other["node_watts"]) == len(entry["node_watts"])):
            change = 100 * (entry["joules_per_1k_tokens"] / other["joules_per_1k_tokens"] - 1)
            text += f"; reference {other['joules_per_1k_tokens']:,.1f} ({change:+.1f}%)"
        out.append(text)
    return out
