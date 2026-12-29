"""Benchmark conditions, identity and reference rules for spark-ds41f; Sonar measures.

Every measurement runs through Sonar (spark_ds41f/sonar.py, the commit upstreams.lock.json
pins): ``bench`` drives Sonar's measurement matrix in-process, ``bench --suite`` runs a Sonar
suite (config/suites/ or a Sonar built-in) as a child process, and ``workload`` is Sonar's
counters-only watch. What stays here is the deployment's: the nodes cooled and the fan
performance curve running before measuring, memory and temperatures watched while it runs
(a breach stops it), the deployment's identity recorded in the run, and which recorded run a
profile compares with.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTER_CONFIG = "config/cluster.json"
sys.path.insert(0, str(ROOT / "scripts"))
import kernel_backend
import topology

from .config import *  # noqa: F401,F403
from .doctor import *  # noqa: F401,F403
from .cluster import *  # noqa: F401,F403
from .build import *  # noqa: F401,F403
from . import energy, sonar

BENCH_SCHEMA = 1


class BenchAbort(RuntimeError):
    """Stop issuing requests; the partial report is still written."""




THERMAL_FIELDS = (
    "temperature.gpu",
    "temperature.gpu.tlimit",
    "clocks.sm",
    "power.draw",
    "clocks_event_reasons_counters.sw_thermal_slowdown",
    "clocks_event_reasons_counters.hw_thermal_slowdown",
    "clocks_event_reasons_counters.sw_power_cap",
    "clocks_event_reasons_counters.hw_power_brake_slowdown",
)
# Stop measuring when a GPU comes within this many degrees of its slowdown limit.
THERMAL_HEADROOM_FLOOR_C = 5.0
# DGX Spark board zones trip a critical shutdown at 104 C; stop well before it.
BOARD_CEILING_C = 98.0


def parse_thermal(text: str) -> dict:
    """One node sample: nvidia-smi fields, then the hottest thermal zone (m°C)."""

    def number(value: str) -> float | None:
        try:
            return float(value)
        except ValueError:
            return None

    values = [number(value) for value in text.strip().split(",")]
    values += [None] * (len(THERMAL_FIELDS) + 1 - len(values))
    gpu, headroom, clock, power, sw_thermal, hw_thermal, sw_power, hw_brake, zone = values[: len(THERMAL_FIELDS) + 1]

    def total(*parts: float | None) -> float | None:
        known = [part for part in parts if part is not None]
        return sum(known) if known else None

    return {
        "complete": all(value is not None and math.isfinite(value) for value in values[:len(THERMAL_FIELDS) + 1]),
        "gpu_c": gpu,
        "headroom_c": headroom,
        "sm_mhz": clock,
        "power_w": power,
        "thermal_slowdown_us": total(sw_thermal, hw_thermal),
        "power_cap_us": total(sw_power, hw_brake),
        "system_c": None if zone is None else zone / 1000,
    }


class MemoryWatch:
    """Per-node memory each second and GPU/board temperatures every fifteen.

    Temperatures change slowly; polling nvidia-smi less often keeps its GPU
    queries out of more of the timed steps. Power samples (energy.py) come from the
    same loop: the GPU's from that query, the whole system's each second where the
    dgx_spbm_power driver is loaded (a sysfs read, no GPU query).
    """

    SCRIPT = (
        'p=; for l in /sys/class/hwmon/hwmon*/power*_label; do '
        '[ "$(cat "${l%/*}/name" 2>/dev/null)" = dgx_spbm_power ] && [ "$(cat "$l" 2>/dev/null)" = sys_total ] '
        '&& p="${l%_label}_input"; done; '
        "i=0; while :; do "
        '[ -n "$p" ] && echo "P $(cat "$p" 2>/dev/null)"; '
        "awk '/^(MemAvailable|SwapTotal|SwapFree):/{v[$1]=$2} "
        'END{print "M", v["MemAvailable:"], v["SwapTotal:"]-v["SwapFree:"]}\' /proc/meminfo; '
        'if [ $((i % 15)) -eq 0 ]; then echo "T $(nvidia-smi --query-gpu='
        + ",".join(THERMAL_FIELDS)
        + " --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '),"
        + '$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)"; fi; '
        "i=$((i + 1)); sleep 1; done"
    )

    def __init__(self, nodes: dict, floor_gib: float, halt) -> None:
        self.floor_kib = floor_gib * 1048576
        self.floor_gib = floor_gib
        self.halt = halt
        self.lock = threading.Lock()
        self.state: dict[str, dict] = {}
        self.thermal: dict[str, dict] = {}
        self.strict_thermal = os.environ.get("SPARK_DS41F_STRICT_TELEMETRY") == "1"
        self.thermal_last: dict[str, float | None] = {}
        self.thermal_errors: dict[str, str] = {}
        # node -> energy.SCOPES key -> [(wall-clock time, watts)]
        self.power: dict[str, dict[str, list]] = {node["name"]: {} for node in nodes["nodes"]}
        self.processes: list[subprocess.Popen] = []
        for node in nodes["nodes"]:
            process = subprocess.Popen(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                    "-o", "ServerAliveInterval=5", ssh_target(nodes, node),
                    shlex.join(["bash", "-c", self.SCRIPT]),
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            self.processes.append(process)
            self.state[node["name"]] = {"last": None}
            self.thermal[node["name"]] = {}
            self.thermal_last[node["name"]] = None
            threading.Thread(
                target=self._read, args=(node["name"], process), daemon=True
            ).start()

    def _read(self, name: str, process: subprocess.Popen) -> None:
        for line in process.stdout:
            kind, _, rest = line.strip().partition(" ")
            if kind == "M":
                self._memory(name, rest)
            elif kind == "T":
                sample = parse_thermal(rest)
                self._power(name, "gpu", sample["power_w"])
                self._temperature(name, sample)
            elif kind == "P":
                self._power(name, "system", int(rest) / 1e6 if rest.isdigit() else None)

    def _power(self, name: str, scope: str, watts: float | None) -> None:
        if watts is not None and math.isfinite(watts):
            with self.lock:
                self.power[name].setdefault(scope, []).append((time.time(), watts))

    def power_samples(self) -> dict[str, dict[str, list]]:
        with self.lock:
            return {name: {scope: list(taken) for scope, taken in kinds.items()} for name, kinds in self.power.items()}

    def _memory(self, name: str, text: str) -> None:
        try:
            available, swap = (int(float(value)) for value in text.split())
        except ValueError:
            return
        with self.lock:
            state = self.state[name]
            state["last"] = time.monotonic()
            state["min_available_kib"] = min(state.get("min_available_kib", available), available)
            state.setdefault("swap_start_kib", swap)
            state["swap_max_kib"] = max(state.get("swap_max_kib", swap), swap)
        if available < self.floor_kib:
            self.halt(
                f"{name}: MemAvailable {available / 1048576:.2f} GiB fell below "
                f"the {self.floor_gib:g} GiB bench floor"
            )

    def _temperature(self, name: str, sample: dict) -> None:
        if self.strict_thermal:
            required = ("gpu_c", "headroom_c", "sm_mhz", "power_w", "system_c",
                        "thermal_slowdown_us", "power_cap_us")
            valid = sample.get("complete") is True and all(
                type(sample.get(key)) in (int, float) and math.isfinite(sample[key]) for key in required)
            with self.lock:
                if valid:
                    self.thermal_last[name] = time.monotonic()
                else:
                    self.thermal_errors.setdefault(name, f"{name}: thermal telemetry is missing, malformed or non-finite")
                problem = self.thermal_errors.get(name)
            if problem:
                self.halt(problem)
                return
        with self.lock:
            state = self.thermal[name]
            for key, better in (("gpu_c", max), ("system_c", max), ("power_w", max), ("headroom_c", min)):
                if sample[key] is not None:
                    state[key] = better(state.get(key, sample[key]), sample[key])
            for key in ("thermal_slowdown_us", "power_cap_us"):
                if sample[key] is not None:
                    state.setdefault(f"{key}_start", sample[key])
                    state[f"{key}_last"] = sample[key]
        board = sample["system_c"]
        if board is not None and board >= BOARD_CEILING_C:
            self.halt(
                f"{name}: board thermal zone at {board:g} C reached the {BOARD_CEILING_C:g} C "
                "bench ceiling (critical trip 104 C)"
            )
        headroom = sample["headroom_c"]
        if headroom is not None and headroom <= THERMAL_HEADROOM_FLOOR_C:
            self.halt(
                f"{name}: GPU at {sample['gpu_c']:g} C is within {headroom:g} C of its "
                "thermal slowdown limit"
            )

    def wait_ready(self, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.thermal_errors:
                    raise BenchAbort(next(iter(self.thermal_errors.values())))
                if (all(state["last"] is not None for state in self.state.values())
                        and (not self.strict_thermal or all(value is not None for value in self.thermal_last.values()))):
                    return
            time.sleep(0.5)
        raise BenchAbort(("memory/thermal" if self.strict_thermal else "memory") + " telemetry did not start on every node")

    def check(self) -> None:
        now = time.monotonic()
        with self.lock:
            if self.thermal_errors:
                raise BenchAbort(next(iter(self.thermal_errors.values())))
            for name, state in self.state.items():
                if state["last"] is None or now - state["last"] > 15:
                    raise BenchAbort(f"{name}: memory telemetry stopped reporting")
                if self.strict_thermal and (self.thermal_last[name] is None or now - self.thermal_last[name] > 45):
                    reason = f"{name}: thermal telemetry stopped reporting"
                    self.thermal_errors.setdefault(name, reason)
                    raise BenchAbort(reason)

    def thermal_summary(self) -> dict:
        summary = {}
        with self.lock:
            for name, state in self.thermal.items():
                if not state:
                    continue
                entry = {
                    "max_gpu_c": state.get("gpu_c"),
                    "min_headroom_c": state.get("headroom_c"),
                    "max_system_c": state.get("system_c"),
                    "max_power_w": state.get("power_w"),
                }
                for key, label in (("thermal_slowdown_us", "thermal_slowdown_ms"), ("power_cap_us", "power_cap_ms")):
                    if f"{key}_last" in state:
                        entry[label] = round((state[f"{key}_last"] - state[f"{key}_start"]) / 1000, 1)
                summary[name] = entry
        return summary

    def close(self) -> dict:
        for process in self.processes:
            process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        with self.lock:
            return {
                name: {
                    "min_available_gib": round(state["min_available_kib"] / 1048576, 2),
                    "swap_growth_gib": round(
                        (state["swap_max_kib"] - state["swap_start_kib"]) / 1048576, 2
                    ),
                }
                for name, state in self.state.items()
                if state["last"] is not None
            }



# Every benchmark or kernel run starts with each node's hottest thermal zone
# below COOL_BELOW_C. If any node is above it, all of them run at the maximum
# fan floor of dgx-spark-fan-control until the last one is below it, then
# their fans return to their usual control (the dgx-fan-control service's
# curve, or firmware automatic) before measuring. Back-to-back boots start at
# 49.5-51.5 C after passive cooldown and droop 6-9 MHz below cold boots (45-47 C),
# while every dgx and spaceport node clears < 49.0 C at fan floor 12 well within
# COOL_TIMEOUT_S.
COOL_BELOW_C = 49.0
COOL_TIMEOUT_S = 900.0
COOL_POLL_S = 5.0
FAN_SERVICE = "dgx-fan-control.service"
HOTTEST_ZONE_QUERY = "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1"

# Before initiating a warm reboot, every node must cool below COOL_BELOW_C,
# dwell at least REBOOT_MIN_COOL_S so residual board/VRM/NIC heat soak conducts
# out, and return to NVIDIA automatic fan control (service stopped, floor state 0)
# with measured dgx_ec_fan tachometers spun down into their low idle range
# (0 < fan1 <= 3400 RPM, 0 < fan2 <= 4800 RPM; idle is ~2700 / 4185 RPM and
# state 2+ floors start at 3600 RPM). Warm-rebooting hot nodes with elevated EC
# fan and thermal traffic risks leaving GB10 latched at its 20 W failsafe clock.
REBOOT_MIN_COOL_S = 120.0
REBOOT_FAN1_LOW_MAX_RPM = 3400
REBOOT_FAN2_LOW_MAX_RPM = 4800
REBOOT_BOOT_TIMEOUT_S = 600.0
REBOOT_THERMAL_FAN_QUERY = (
    "t=$(awk '$1+0 > 0 && $1+0 <= 200000 && $1+0 > m { m = $1+0 } END { if (m > 0) print m }' "
    "/sys/class/thermal/thermal_zone*/temp 2>/dev/null); "
    f"if systemctl is-active --quiet {FAN_SERVICE} 2>/dev/null; then svc=1; else svc=0; fi; "
    "fl=; for d in /sys/class/thermal/cooling_device*; do "
    '[ "$(cat "$d/type" 2>/dev/null)" = dgx_ec_fan_floor ] && fl=$(cat "$d/cur_state" 2>/dev/null) && break; '
    "done; "
    "f1=; f2=; for d in /sys/class/hwmon/hwmon*; do "
    'if [ "$(cat "$d/name" 2>/dev/null)" = dgx_ec_fan ]; then '
    'f1=$(cat "$d/fan1_input" 2>/dev/null); f2=$(cat "$d/fan2_input" 2>/dev/null); break; fi; '
    "done; "
    'printf "temp_mc=%s\\nservice=%s\\nfloor=%s\\nfan1=%s\\nfan2=%s\\n" "$t" "$svc" "$fl" "$f1" "$f2"'
)


def hottest_zone_c(nodes: dict, node: dict) -> float | None:
    result = run_ssh(nodes, node, "sh", "-c", HOTTEST_ZONE_QUERY)
    try:
        return int(result.stdout.strip()) / 1000
    except ValueError:
        return None


def take_fan_control(
    nodes: dict,
    node: dict,
    *,
    attempts: int = 3,
    retry_delay_s: float = 0.5,
) -> dict:
    """Pause the dgx-fan-control service and select the maximum fan floor."""
    service = run_ssh(nodes, node, "systemctl", "is-active", "--quiet", FAN_SERVICE).returncode == 0
    active = service
    for attempt in range(attempts):
        if attempt > 0:
            active = run_ssh(nodes, node, "systemctl", "is-active", "--quiet", FAN_SERVICE).returncode == 0
            service = service or active
        stopped_ok = (
            not active
            or run_ssh(nodes, node, "sudo", "-n", "systemctl", "stop", FAN_SERVICE).returncode == 0
        )
        if stopped_ok and run_ssh(nodes, node, "sudo", "-n", "dgx-fan-control", "set-state", "12").returncode == 0:
            return {"service": service, "floor": True}
        if attempt + 1 < attempts and retry_delay_s > 0:
            time.sleep(retry_delay_s)
    return {"service": service, "floor": False}


def restore_fan_control(nodes: dict, node: dict, control: dict) -> str | None:
    """Return the node to the fan control it had before take_fan_control."""
    if control["service"]:
        # These intentional cooling cycles can exhaust systemd's start-rate
        # budget even though the daemon exited successfully each time.
        reset = run_ssh(nodes, node, "sudo", "-n", "systemctl", "reset-failed", FAN_SERVICE)
        if reset.returncode:
            return f"FAILED: reset start-rate limit for {FAN_SERVICE}"
        restored = run_ssh(nodes, node, "sudo", "-n", "systemctl", "start", FAN_SERVICE)
        if restored.returncode:
            return f"FAILED: {FAN_SERVICE}"
        active = run_ssh(nodes, node, "systemctl", "is-active", "--quiet", FAN_SERVICE)
        return FAN_SERVICE if active.returncode == 0 else f"FAILED: {FAN_SERVICE} is not active"
    if control["floor"]:
        restored = run_ssh(nodes, node, "sudo", "-n", "dgx-fan-control", "automatic")
        return "automatic" if restored.returncode == 0 else "FAILED: automatic"
    return None


def cool_nodes(
    nodes: dict,
    targets: list[dict],
    below_c: float,
    timeout_s: float,
    poll_s: float = COOL_POLL_S,
    fan_control: bool = True,
) -> list[dict]:
    """Bring every target node's hottest zone below below_c, cooling them together.

    When any node is at or above the threshold, every target gets the maximum
    fan floor until the last one is below it, so the wait cools them all. Each
    node's usual fan control then returns. A node without the fan-floor control
    (not installed, or a site with host.fan_control false) cools at its own
    fans' pace: the wait is the same, and when such a node is still warm after
    timeout_s the run goes on with a warning, since nothing more can cool it.
    Raises RuntimeError when a node cannot be read, when an installed fan
    control cannot select its floor, or when nodes that all have the floor do
    not cool within timeout_s; the fans are restored on every path.
    """
    if below_c <= 0 or not targets:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        def readings() -> list[float | None]:
            return list(pool.map(lambda node: hottest_zone_c(nodes, node), targets))

        temperatures = readings()
        unreadable = [node["name"] for node, value in zip(targets, temperatures) if value is None]
        if unreadable:
            raise RuntimeError(f"cannot read the thermal zones of {', '.join(unreadable)}")
        records = [
            {"node": node["name"], "start_c": value, "cooled": False, "seconds": 0.0, "final_c": value}
            for node, value in zip(targets, temperatures)
        ]
        if all(value < below_c for value in temperatures):
            return records
        hot = ", ".join(f"{r['node']} {r['start_c']:.1f} C" for r in records if r["start_c"] >= below_c)
        if fan_control:
            controls = list(pool.map(lambda node: take_fan_control(nodes, node), targets))
        else:
            controls = [{"service": False, "floor": False} for _ in targets]
        passive = [node["name"] for node, control in zip(targets, controls) if not control["floor"]]
        if not passive:
            print(f"cooling: {hot}; every node at fan floor 12 until all are below {below_c:g} C", flush=True)
        elif len(passive) == len(targets):
            print(f"cooling: {hot}; no fan control here, waiting until all are below {below_c:g} C", flush=True)
        else:
            print(f"cooling: {hot}; fan floor 12 where it is installed ({', '.join(passive)} "
                  f"without fan control) until all are below {below_c:g} C", flush=True)
        began = time.monotonic()
        timed_out = False
        try:
            # An installed service whose floor cannot be selected is a broken fan control,
            # not an absent one.
            broken = [node["name"] for node, control in zip(targets, controls)
                      if control["service"] and not control["floor"]]
            if broken:
                raise RuntimeError(f"cannot select maximum fan floor on {', '.join(broken)}")
            while not all(value is not None and value < below_c for value in temperatures):
                if time.monotonic() - began > timeout_s:
                    still = ", ".join(
                        f"{node['name']} {value} C"
                        for node, value in zip(targets, temperatures)
                        if value is None or value >= below_c
                    )
                    if not passive:
                        raise RuntimeError(f"still at or above {below_c:g} C after {timeout_s:g} s: {still}")
                    timed_out = True
                    print(f"WARN: cooling: still at or above {below_c:g} C after {timeout_s:g} s without fan "
                          f"control on {', '.join(passive)}: {still}; measuring from there", flush=True)
                    break
                time.sleep(poll_s)
                temperatures = readings()
        finally:
            restored = list(pool.map(
                lambda pair: restore_fan_control(nodes, pair[0], pair[1]), zip(targets, controls)
            ))
            seconds = round(time.monotonic() - began, 1)
            for record, value, control, result in zip(records, temperatures, controls, restored):
                record.update(cooled=True, seconds=seconds, final_c=value,
                              fan_floor=12 if control["floor"] else None, restored=result)
                if timed_out:
                    record["timed_out"] = True
            failed = [f"{node['name']}: {result}" for node, result in zip(targets, restored)
                      if str(result).startswith("FAILED")]
            if failed:
                raise RuntimeError("cannot restore fan control: " + "; ".join(failed))
    print("cooling: " + ", ".join(f"{r['node']} {r['final_c']:.1f} C" for r in records)
          + f" after {seconds:g} s" + ("; fans restored" if len(passive) < len(targets) else ""), flush=True)
    return records


def parse_reboot_thermal_fan(text: str) -> dict | None:
    """Decode one REBOOT_THERMAL_FAN_QUERY sample, or None if thermal zones are unreadable."""
    fields: dict[str, str] = {}
    for raw_line in text.splitlines():
        key, sep, value = raw_line.strip().partition("=")
        if sep:
            fields[key] = value.strip()
    if "temp_mc" not in fields or not fields["temp_mc"]:
        return None
    try:
        temp_mc = int(fields["temp_mc"])
    except ValueError:
        return None
    if not (0 < temp_mc <= 200_000):
        return None

    def optional_int(key: str) -> tuple[bool, int | None]:
        raw = fields.get(key, "")
        if not raw:
            return True, None
        try:
            return True, int(raw)
        except ValueError:
            return False, None

    ok_floor, floor_state = optional_int("floor")
    ok_fan1, fan1_rpm = optional_int("fan1")
    ok_fan2, fan2_rpm = optional_int("fan2")
    if not (ok_floor and ok_fan1 and ok_fan2):
        return None
    return {
        "temp_c": temp_mc / 1000.0,
        "service_active": fields.get("service") == "1",
        "floor_state": floor_state,
        "fan1_rpm": fan1_rpm,
        "fan2_rpm": fan2_rpm,
    }


def node_reboot_thermal_fan(nodes: dict, node: dict) -> dict | None:
    """Read one node's hottest thermal zone, fan service state, EC floor and fan RPMs."""
    result = run_ssh(nodes, node, "sh", "-c", REBOOT_THERMAL_FAN_QUERY)
    if result.returncode:
        return None
    return parse_reboot_thermal_fan(result.stdout)


def fan_is_low(
    state: dict,
    *,
    require_automatic_policy: bool = True,
    fan1_max_rpm: int = REBOOT_FAN1_LOW_MAX_RPM,
    fan2_max_rpm: int = REBOOT_FAN2_LOW_MAX_RPM,
) -> bool:
    """Whether a node's fans are in their low automatic idle state (and not stopped at 0 RPM)."""
    if require_automatic_policy:
        if state.get("service_active"):
            return False
        if state.get("floor_state") not in (None, 0):
            return False
    fan1 = state.get("fan1_rpm")
    if fan1 is not None and not (0 < fan1 <= fan1_max_rpm):
        return False
    fan2 = state.get("fan2_rpm")
    if fan2 is not None and not (0 < fan2 <= fan2_max_rpm):
        return False
    return True


def describe_reboot_thermal_fan(name: str, state: dict | None, *, fan_control: bool = True) -> str:
    """Human-readable thermal and fan summary for reboot plans and errors."""
    if state is None:
        return f"{name} unreadable"
    parts = []
    if state.get("service_active"):
        parts.append("service active")
    if state.get("floor_state") is not None:
        parts.append(f"state {state['floor_state']}/12")
    if state.get("fan1_rpm") is not None or state.get("fan2_rpm") is not None:
        f1 = state["fan1_rpm"] if state.get("fan1_rpm") is not None else "?"
        f2 = state["fan2_rpm"] if state.get("fan2_rpm") is not None else "?"
        stopped = (state.get("fan1_rpm") == 0) or (state.get("fan2_rpm") == 0)
        low = fan_is_low(state, require_automatic_policy=False)
        tag = "stopped" if stopped else ("low" if low else "elevated")
        parts.append(f"fans {f1}/{f2} RPM ({tag})")
    elif not parts:
        parts.append("no dgx_ec_fan telemetry")
    return f"{name} {state['temp_c']:.1f} C ({', '.join(parts)})"


def prepare_fan_for_reboot(
    nodes: dict,
    node: dict,
    state: dict,
    *,
    fan_control: bool = True,
) -> str | None:
    """Stop dgx-fan-control.service and select NVIDIA automatic fan control (state 0/12).

    Leaving the userland daemon stopped and the EC floor at 0 avoids Arm FF-A EC
    writes during shutdown and lets firmware thermal hysteresis spin both fans
    down to their low idle state before systemctl reboot runs.
    """
    if not fan_control:
        return None
    has_service = bool(state.get("service_active"))
    has_floor = state.get("floor_state") is not None
    if not has_service and not has_floor:
        return None
    if has_service or run_ssh(nodes, node, "systemctl", "is-active", "--quiet", FAN_SERVICE).returncode == 0:
        if run_ssh(nodes, node, "sudo", "-n", "systemctl", "stop", FAN_SERVICE).returncode:
            return f"FAILED: stop {FAN_SERVICE}"
    if has_floor or has_service:
        if run_ssh(nodes, node, "sudo", "-n", "dgx-fan-control", "automatic").returncode:
            return "FAILED: automatic"
        return "automatic"
    return None


def cool_for_reboot(
    nodes: dict,
    targets: list[dict],
    below_c: float = COOL_BELOW_C,
    timeout_s: float = COOL_TIMEOUT_S,
    *,
    min_cool_s: float = REBOOT_MIN_COOL_S,
    poll_s: float = COOL_POLL_S,
    fan_control: bool = True,
) -> list[dict]:
    """Cool every target node and settle fans into the low state before a warm reboot.

    Enforces three simultaneous conditions across every target node before
    allowing a reboot:
    1. Every node's hottest thermal zone is strictly below ``below_c`` (default 49 C,
       when ``below_c > 0``), actively pre-cooling at fan floor 12 to ``below_c - 1 C``
       first whenever any node starts warm and ``fan_control`` is enabled.
    2. ``dgx-fan-control.service`` is stopped, the EC floor is returned to ``0``
       (NVIDIA automatic), and measured ``dgx_ec_fan`` tachometers have spun down to
       the low idle state (``0 < fan1 <= 3400 RPM``, ``0 < fan2 <= 4800 RPM``).
    3. At least ``min_cool_s`` seconds (default 120 s) have elapsed so deep board,
       VRM and ConnectX-7 thermal mass conducts out and EC fan hysteresis settles,
       including on nodes without ``dgx_ec_fan`` telemetry.

    Unlike ``cool_nodes`` before a measurement, a timeout here always raises
    ``RuntimeError`` (even on passive nodes) so a hot node is never warm-rebooted.
    """
    min_cool_s = max(0.0, float(min_cool_s))
    if not targets or (below_c <= 0 and min_cool_s <= 0 and not fan_control):
        return []
    began = time.monotonic()
    active_target_c = max(35.0, below_c - 1.0) if below_c > 0 else 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        def read_all() -> list[dict | None]:
            return list(pool.map(lambda node: node_reboot_thermal_fan(nodes, node), targets))

        def check_readable(states: list[dict | None]) -> list[dict]:
            unreadable = [node["name"] for node, state in zip(targets, states) if state is None]
            if unreadable:
                raise RuntimeError(f"cannot read thermal/fan state of {', '.join(unreadable)}")
            return [state for state in states if state is not None]

        states = check_readable(read_all())
        start_temps = [state["temp_c"] for state in states]
        prepared_modes: list[str | None] = [None] * len(targets)
        used_floor = [False] * len(targets)

        def precool_and_set_automatic(current: list[dict]) -> list[dict]:
            nonlocal prepared_modes
            if fan_control and below_c > 0 and any(state["temp_c"] >= below_c for state in current):
                hot = ", ".join(
                    f"{node['name']} {state['temp_c']:.1f} C"
                    for node, state in zip(targets, current)
                    if state["temp_c"] >= below_c
                )
                controls = list(pool.map(lambda node: take_fan_control(nodes, node), targets))
                for idx, control in enumerate(controls):
                    if control["floor"]:
                        used_floor[idx] = True
                try:
                    broken = [
                        node["name"]
                        for node, state, control in zip(targets, current, controls)
                        if (control["service"] or state["floor_state"] is not None) and not control["floor"]
                    ]
                    if broken:
                        raise RuntimeError(f"cannot select maximum fan floor on {', '.join(broken)}")
                    if any(control["floor"] for control in controls):
                        print(
                            f"reboot cooling: {hot}; fan floor 12 until below {active_target_c:g} C "
                            "before automatic spin-down",
                            flush=True,
                        )
                    while not all(
                        state["temp_c"] < (active_target_c if control["floor"] else below_c)
                        for state, control in zip(current, controls)
                    ):
                        if time.monotonic() - began > timeout_s:
                            still = ", ".join(
                                describe_reboot_thermal_fan(node["name"], state, fan_control=fan_control)
                                for node, state in zip(targets, current)
                            )
                            raise RuntimeError(
                                f"reboot cooling timed out after {timeout_s:g} s during active pre-cool: {still}"
                            )
                        time.sleep(poll_s)
                        current = check_readable(read_all())
                finally:
                    synthetic = [
                        {
                            **state,
                            "service_active": state["service_active"] or control["service"],
                            "floor_state": 12 if control["floor"] else state["floor_state"],
                        }
                        for state, control in zip(current, controls)
                    ]
                    prepared_modes = list(
                        pool.map(
                            lambda pair: prepare_fan_for_reboot(
                                nodes, pair[0], pair[1], fan_control=fan_control
                            ),
                            zip(targets, synthetic),
                        )
                    )
                    failed = [
                        f"{node['name']}: {mode}"
                        for node, mode in zip(targets, prepared_modes)
                        if str(mode).startswith("FAILED")
                    ]
                    if failed:
                        raise RuntimeError("cannot return fans to automatic before reboot: " + "; ".join(failed))
                return check_readable(read_all())

            prepared_modes = list(
                pool.map(
                    lambda pair: prepare_fan_for_reboot(nodes, pair[0], pair[1], fan_control=fan_control),
                    zip(targets, current),
                )
            )
            failed = [
                f"{node['name']}: {mode}"
                for node, mode in zip(targets, prepared_modes)
                if str(mode).startswith("FAILED")
            ]
            if failed:
                raise RuntimeError("cannot return fans to automatic before reboot: " + "; ".join(failed))
            if any(mode is not None for mode in prepared_modes):
                return check_readable(read_all())
            return current

        states = precool_and_set_automatic(states)

        def node_ready(state: dict) -> bool:
            temp_ok = below_c <= 0 or state["temp_c"] < below_c
            fan_ok = fan_is_low(state, require_automatic_policy=fan_control)
            return temp_ok and fan_ok

        elapsed = time.monotonic() - began
        if not (elapsed >= min_cool_s and all(node_ready(state) for state in states)):
            summary = ", ".join(
                describe_reboot_thermal_fan(node["name"], state, fan_control=fan_control)
                for node, state in zip(targets, states)
            )
            clauses = []
            if below_c > 0:
                clauses.append(f"below {below_c:g} C")
            clauses.append("fans in low automatic state")
            if min_cool_s > 0:
                clauses.append(f">= {min_cool_s:g} s settle dwell")
            print(f"reboot cooling: {summary}; waiting for {', '.join(clauses)}", flush=True)

        while True:
            elapsed = time.monotonic() - began
            ready_flags = [node_ready(state) for state in states]
            if elapsed >= min_cool_s and all(ready_flags):
                break
            if elapsed > timeout_s:
                still = ", ".join(
                    describe_reboot_thermal_fan(node["name"], state, fan_control=fan_control)
                    for node, state in zip(targets, states)
                )
                raise RuntimeError(
                    f"nodes not cool and fan-low for reboot after {elapsed:.1f} s "
                    f"(limit {timeout_s:g} s, min dwell {min_cool_s:g} s): {still}"
                )
            if (
                fan_control
                and below_c > 0
                and any(
                    (state["floor_state"] is not None or state["service_active"]) and state["temp_c"] >= below_c
                    for state in states
                )
            ):
                states = precool_and_set_automatic(states)
                continue
            wait_s = min(poll_s, max(0.1, min_cool_s - elapsed)) if all(ready_flags) else poll_s
            time.sleep(wait_s)
            states = check_readable(read_all())

        seconds = round(time.monotonic() - began, 1)
        records = [
            {
                "node": node["name"],
                "start_c": start_c,
                "final_c": state["temp_c"],
                "seconds": seconds,
                "min_cool_s": min_cool_s,
                "fan_floor": 12 if floor_used else None,
                "prepared": prepared,
                "floor_state": state["floor_state"],
                "fan1_rpm": state["fan1_rpm"],
                "fan2_rpm": state["fan2_rpm"],
                "fan_low": fan_is_low(state, require_automatic_policy=fan_control),
            }
            for node, start_c, state, floor_used, prepared in zip(
                targets, start_temps, states, used_floor, prepared_modes
            )
        ]
    print(
        "reboot cooling: "
        + ", ".join(
            describe_reboot_thermal_fan(node["name"], state, fan_control=fan_control)
            for node, state in zip(targets, states)
        )
        + f" after {seconds:g} s; ready to reboot",
        flush=True,
    )
    return records


# A benchmark measures under one fan policy whatever a site serves with: the
# dgx-fan-control service's performance curve, started where it is installed but
# not running and stopped again afterwards. A node whose installed service does not
# start stops the benchmark; a node without fan control is measured with a warning,
# and its numbers are not comparable with a reference that ran the curve.
def start_fan_curve(nodes: dict, targets: list[dict],
                    fan_control: bool = True) -> list[dict]:
    """Run the dgx-fan-control performance curve on every target for a benchmark."""
    if not fan_control:
        return []

    def start(node: dict) -> dict:
        record = {"node": node["name"], "service": "active", "started": False}
        if run_ssh(nodes, node, "systemctl", "is-active", "--quiet", FAN_SERVICE).returncode == 0:
            return record
        if run_ssh(nodes, node, "systemctl", "cat", FAN_SERVICE).returncode:
            record["service"] = "absent"
            return record
        record["service"] = "inactive"
        # Cooling may just have cycled the service; clear its start-rate limit.
        run_ssh(nodes, node, "sudo", "-n", "systemctl", "reset-failed", FAN_SERVICE)
        started = run_ssh(nodes, node, "sudo", "-n", "systemctl", "start", FAN_SERVICE)
        record["started"] = started.returncode == 0
        if started.returncode:
            record["error"] = (started.stderr or "").strip() or f"systemctl start exited {started.returncode}"
        return record

    if not targets:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        records = list(pool.map(start, targets))
    states = []
    for record in records:
        if record["started"]:
            states.append(f"{record['node']} started")
        elif record["service"] == "active":
            states.append(f"{record['node']} already running")
        elif record["service"] == "absent":
            states.append(f"{record['node']} not installed")
        else:
            states.append(f"{record['node']} failed to start: {record['error']}")
    print("fan curve: " + ", ".join(states), flush=True)
    return records


def fan_curve_failed(records: list[dict]) -> bool:
    """Whether an installed fan service did not start. A node without the service has no
    fan control to run: it is reported and measured as it is."""
    return any(record["service"] == "inactive" and not record["started"] for record in records)


def fan_curve_problems(records: list[dict]) -> list[str]:
    """The nodes start_fan_curve could not put on the performance curve."""
    problems = []
    for record in records:
        if record["service"] == "absent":
            problems.append(f"{record['node']}: dgx-fan-control.service is not installed (see doctor --live)")
        elif record["service"] == "inactive" and not record["started"]:
            problems.append(f"{record['node']}: dgx-fan-control.service did not start: {record['error']}")
    return problems


def stop_fan_curve(nodes: dict, targets: list[dict], records: list[dict]) -> list[str]:
    """Stop the curve where start_fan_curve started it; return what could not be stopped.

    The service returns its node to firmware automatic control when it stops.
    """
    started = [(node, record) for node, record in zip(targets, records) if record.get("started")]
    if not started:
        return []

    def stop(pair: tuple[dict, dict]) -> str | None:
        node, record = pair
        stopped = run_ssh(nodes, node, "sudo", "-n", "systemctl", "stop", FAN_SERVICE)
        record["stopped"] = stopped.returncode == 0
        return None if stopped.returncode == 0 else f"{node['name']}: cannot stop {FAN_SERVICE}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(started)) as pool:
        failures = [failure for failure in pool.map(stop, started) if failure]
    print("fan curve: stopped on " + ", ".join(node["name"] for node, _ in started), flush=True)
    return failures



def serve_arg(cluster: dict, flag: str) -> str | None:
    arguments = cluster["serve_args"]
    return arguments[arguments.index(flag) + 1] if flag in arguments else None


def bench_identity(cluster: dict, nodes: dict, config_name: str, config_path: Path) -> dict:
    name = cluster["container"]["name"]
    images = {}
    inspection_problems = []
    identity = {
        "cluster_config": config_name,
        "cluster_config_sha256": sha256(config_path),
        "nodes_config": cluster.get("nodes_config", "config/nodes.json"),
        "topology": nodes,
        "transport": topology.transport(cluster),
        "kernel_backend": kernel_backend.backend(cluster),
        "promoted_baseline": cluster.get("promoted_baseline"),
        "image": cluster["container"]["image"],
        "client_commit": repository_revision(),
        "client_dirty": bool(repository_dirty()),
        "client_host": socket.gethostname(),
        "client_stream_policy": sonar.stream_policy(),
        "sonar": sonar.revision(),
        "nodes": {},
    }
    glp = cluster.get("glp")
    if isinstance(glp, dict) and glp:
        glp_identity = {
            "served_model_name": glp.get("served_model_name"),
            "repo": glp.get("repo"),
            "revision": glp.get("revision"),
            "file": glp.get("file"),
            "sha256": glp.get("sha256"),
            "alpha": glp.get("alpha"),
            "generation_defaults": glp.get("generation_defaults"),
            "boot_lines": [],
        }
        head = next((node for node in nodes["nodes"] if node.get("head")), nodes["nodes"][0])
        logs = run_ssh(
            nodes,
            head,
            "sh",
            "-c",
            f"docker logs {shlex.quote(name)} 2>&1 | grep -E 'GLP (file|steering on)' | head -n 4 || true",
        )
        if logs.returncode == 0 and logs.stdout.strip():
            glp_identity["boot_lines"] = [line.strip() for line in logs.stdout.splitlines() if line.strip()]
        identity["glp"] = glp_identity
    for node in nodes["nodes"]:
        container = run_ssh(nodes, node, "docker", "inspect", "--format", "{{.Image}} {{.State.StartedAt}}", name)
        checkout = run_ssh(nodes, node, "git", "-C", repository_path(cluster), "rev-parse", "HEAD")
        image_id, _, started_at = (container.stdout.strip() if container.returncode == 0 else "").partition(" ")
        identity["nodes"][node["name"]] = {
            "image_id": image_id or None,
            "container_started_at": started_at or None,
            "checkout": checkout.stdout.strip() or None,
            "code": recorded_code(run_ssh(nodes, node, "docker", "inspect", "--format",
                                          f'{{{{index .Config.Labels "{CODE_LABEL}"}}}}', name).stdout),
        }
        try:
            image = read_running_image(nodes, node, image_id)
        except ValueError as error:
            inspection_problems.append(f"{node['name']}: {error}")
        else:
            images[node["name"]] = image
            identity["nodes"][node["name"]].update(image_content_identity(image))
            identity["nodes"][node["name"]]["image_labels"] = image["Config"].get("Labels") or {}
    inspection_problems.extend(running_image_problems(cluster, images))
    problems, warnings = split_findings(live_doctor(cluster, nodes))
    identity["live_problems"] = list(dict.fromkeys(str(problem) for problem in [*inspection_problems, *problems]))
    identity["live_warnings"] = [str(warning) for warning in warnings]
    return identity


# What a reference run must share with the run compared against it: across node
# counts, transports or kernel families the numbers describe different systems.
BENCH_SHAPE = ("nodes", "transport", "kernel_backend")


def bench_shape(identity: dict) -> dict:
    """The node count, transport and kernel family a report's identity records.
    None marks a field it does not record."""
    nodes = (identity.get("topology") or {}).get("nodes")
    return {
        "nodes": len(nodes) if nodes else None,
        "transport": identity.get("transport"),
        "kernel_backend": identity.get("kernel_backend"),
    }


def profile_shape(cluster: dict, nodes: dict) -> dict:
    return bench_shape(
        {"topology": nodes, "transport": topology.transport(cluster), "kernel_backend": kernel_backend.backend(cluster)}
    )


def shape_differences(run: dict, reference: dict) -> tuple[list[str], list[str]]:
    """The fields whose recorded values differ, and those either side does not record."""
    unrecorded = [key for key in BENCH_SHAPE if run[key] is None or reference[key] is None]
    return [key for key in BENCH_SHAPE if key not in unrecorded and run[key] != reference[key]], unrecorded


def shape_text(shape: dict, keys: list[str]) -> str:
    return ", ".join(f"{key} {shape[key]}" for key in keys)


def reference_identity(path: Path) -> dict:
    """The identity a reference run records: a bench report's, or a suite run's
    (the metadata bench --suite stores in the run directory's suite.json)."""
    if path.is_dir():
        index = json.loads((path / "suite.json").read_text(encoding="utf-8"))
        return (index.get("metadata") or {}).get("identity") or {}
    return json.loads(path.read_text(encoding="utf-8")).get("identity") or {}


def is_suite_run(path: Path) -> bool:
    return (path / "suite.json").is_file()


def benchmark_reference(cluster: dict) -> tuple[Path, bool]:
    """A profile's default reference run, and whether the profile names it. A
    profile whose topology differs from its baseline's reference run names its
    own with benchmark_reference."""
    if "benchmark_reference" in cluster:
        return repository_config_path(cluster["benchmark_reference"]), True
    return ROOT / "manifests/benchmarks" / f"{cluster.get('promoted_baseline')}.json", False


def benchmark_reference_problems(cluster: dict, nodes: dict) -> list[str]:
    """A benchmark_reference must name an existing run of the profile's own shape."""
    raw = cluster.get("benchmark_reference")
    if raw is None:
        return []
    if not isinstance(raw, str) or not raw or Path(raw).is_absolute() or not (ROOT / raw).resolve().is_relative_to(ROOT):
        return ["benchmark_reference must be a bench.json or suite run directory relative to the repository root"]
    path = ROOT / raw
    if not (path.is_file() or is_suite_run(path)):
        return [f"benchmark_reference does not exist: {raw}"]
    reference = bench_shape(reference_identity(path))
    profile = profile_shape(cluster, nodes)
    differing, unrecorded = shape_differences(profile, reference)
    problems: list[str] = []
    if differing:
        problems.append(
            f"benchmark_reference {raw} was measured with {shape_text(reference, differing)}; "
            f"this profile has {shape_text(profile, differing)}"
        )
    if unrecorded:
        problems.append(Warn(f"benchmark_reference {raw} does not record {', '.join(unrecorded)}; bench cannot check them"))
    return problems




def batch_invariance_problems(report: dict) -> list[str]:
    """Intra-run temperature-0 batch-invariance failures in suites.decode.samples.

    Every decode concurrency point repeats one temperature-0 prompt, so every request at
    c1..cN must match that prompt's c1 solo output_sha256 (and have distinct_outputs <= 1).
    """
    samples = ((report.get("suites") or {}).get("decode") or {}).get("samples") or {}
    if not isinstance(samples, dict):
        return []
    solo_by_case: dict[str, str] = {}
    problems: list[str] = []

    for point, point_samples in sorted(samples.items()):
        case, sep, width = point.rpartition("-c")
        if sep != "-c" or width != "1" or not isinstance(point_samples, list):
            continue
        hashes: list[str] = [
            req["output_sha256"]
            for sample in point_samples if isinstance(sample, dict)
            for req in (sample.get("requests") or []) if isinstance(req, dict) and req.get("output_sha256")
        ]
        uniq = sorted(set(hashes))
        if len(uniq) > 1:
            problems.append(
                f"{point} solo temperature-0 output was not repeatable ({len(uniq)} distinct hashes: "
                f"{', '.join(h[:12] for h in uniq[:4])})"
            )
        elif len(uniq) == 1:
            solo_by_case[case] = uniq[0]

    for point, point_samples in sorted(samples.items()):
        if not isinstance(point_samples, list):
            continue
        case, sep, width = point.rpartition("-c")
        is_c1 = sep == "-c" and width == "1"
        solo_hash = solo_by_case.get(case) if sep == "-c" and width.isdigit() else None
        for si, sample in enumerate(point_samples):
            if not isinstance(sample, dict):
                continue
            reqs = sample.get("requests") or []
            recorded_hashes = [
                (ri, req["output_sha256"])
                for ri, req in enumerate(reqs)
                if isinstance(req, dict) and req.get("output_sha256")
            ]
            if solo_hash is not None and not is_c1 and recorded_hashes:
                for ri, h in recorded_hashes:
                    if h != solo_hash:
                        problems.append(
                            f"{point} sample[{si}] request[{ri}] output {h[:12]} "
                            f"differs from solo {case}-c1 {solo_hash[:12]}"
                        )
            elif len({h for _, h in recorded_hashes}) > 1:
                if not is_c1:
                    uniq = sorted({h[:12] for _, h in recorded_hashes})
                    problems.append(
                        f"{point} sample[{si}] produced {len(uniq)} distinct temperature-0 outputs "
                        f"({', '.join(uniq[:4])})"
                    )
            elif (sample.get("distinct_outputs") or 0) > 1:
                problems.append(
                    f"{point} sample[{si}] recorded distinct_outputs={sample['distinct_outputs']} at temperature 0"
                )
    return problems


def changed_text_points(report: dict, reference: dict | None) -> list[str]:
    """Decode points whose generated text is not the reference's. A point repeats one prompt,
    so its tokens per step, and with them its tok/s, belong to that one text."""

    def texts(run: dict) -> dict[str, set[str]]:
        samples = ((run.get("suites") or {}).get("decode") or {}).get("samples") or {}
        return {
            point: {
                request["output_sha256"]
                for sample in point_samples
                for request in sample.get("requests") or []
                if request.get("output_sha256")
            }
            for point, point_samples in samples.items()
        }

    ours, theirs = texts(report), texts(reference or {})
    return [
        point for point, written in ours.items()
        if written and theirs.get(point) and written.isdisjoint(theirs[point])
    ]


def bench_rows(report: dict, reference: dict | None, tolerance: float) -> tuple[list[str], list[str]]:
    """Summary lines and regressions against the reference run: Sonar's rows of every suite,
    then each node's memory and temperatures (a node that spent time in thermal slowdown makes
    the run incomparable)."""
    lines, regressions = sonar.module("matrix").rows(report, reference, tolerance)
    if invariance := batch_invariance_problems(report):
        for problem in invariance:
            lines.append(f"FAIL: temperature-0 batch invariance: {problem}")
            regressions.append(f"temperature-0 batch invariance: {problem}")
    if changed := changed_text_points(report, reference):
        lines.append(
            f"WARN: {', '.join(changed)} generated other text than the reference: "
            "compare step_ms there, not tok/s, and take tok/s from the single-stream and c32 suites"
        )
    for name, memory in report.get("memory", {}).items():
        lines.append(
            f"{name}: min MemAvailable {memory['min_available_gib']} GiB, "
            f"swap growth {memory['swap_growth_gib']} GiB"
        )
    for name, thermal in report.get("thermal", {}).items():
        lines.append(
            f"{name}: GPU max {thermal.get('max_gpu_c')} C "
            f"({thermal.get('min_headroom_c')} C below its limit at the closest), "
            f"board max {thermal.get('max_system_c')} C, power max {thermal.get('max_power_w')} W, "
            f"thermal slowdown {thermal.get('thermal_slowdown_ms')} ms"
        )
        if thermal.get("thermal_slowdown_ms"):
            regressions.append(
                f"{name} spent {thermal['thermal_slowdown_ms']} ms in thermal slowdown; "
                "results are not comparable"
            )
    return lines, regressions


def command_sonar(args: argparse.Namespace) -> int:
    """The pinned Sonar, as a command: ``bin/spark sonar run URL ...``."""
    try:
        path = sonar.checkout()
    except sonar.SonarUnavailable as error:
        print(f"ERROR: {error}")
        return 2
    if args.path:
        print(path)
        return 0
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    if arguments[:1] == ["suite"]:
        arguments = sonar.suite_arguments(arguments)
    return sonar.run(*arguments) if arguments else sonar.run("--help")


def command_workload(args: argparse.Namespace) -> int:
    """What the live service did over a window, from its counters alone (Sonar's watch)."""
    cluster, nodes, _ = configuration(args)
    head = next(node for node in nodes["nodes"] if node["head"])
    base = (args.url or f"http://{head['management_ip']}:{serve_arg(cluster, '--port')}").rstrip("/")
    run = args.run[1:] if args.run and args.run[0] == "--" else args.run
    workload = sonar.module("workload")
    summary, returncode = workload.watch(base, duration=args.duration, interval=args.interval, run=run or None)
    summary["label"] = args.label
    summary["command"] = run or None
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(workload.format_workload(summary))
    return returncode


# bench --suite exits 2 when it measured nothing (it refused), 1 when a step failed or the
# run was halted (the other steps' results stand), 0 otherwise.
SUITE_REFUSED, SUITE_FAILED = 2, 1


def suite_reference(args: argparse.Namespace, cluster: dict, nodes: dict, definition: dict,
                    digest: str) -> tuple[Path | None, str | None]:
    """The suite run to compare with, or a reason to refuse. The default is the profile's
    benchmark_reference when it is a run of the same suite and shape; a default of another
    suite or shape is refused, an explicit one of another shape only warns."""
    if args.compare == "none":
        return None, None
    if args.compare is None:
        path, _ = benchmark_reference(cluster)
        if not is_suite_run(path):
            print(f"no suite run to compare with ({path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} "
                  "is not one)")
            return None, None
    else:
        path = Path(args.compare) if Path(args.compare).is_absolute() else ROOT / args.compare
        if not is_suite_run(path):
            return None, f"--compare {args.compare} is not a suite run directory (no suite.json)"
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    index = json.loads((path / "suite.json").read_text(encoding="utf-8"))
    if index["suite_sha256"] != digest:
        return None, (f"reference {shown} is a run of suite {index['suite']['name']} {index['suite_sha256'][:12]}, "
                      f"this run's is {definition['name']} {digest[:12]}; a changed suite is a new suite: "
                      "pass --compare with a run of this suite, or --compare none")
    run, ref = profile_shape(cluster, nodes), bench_shape(reference_identity(path))
    differing, unrecorded = shape_differences(run, ref)
    if unrecorded:
        print(f"WARN: cannot compare {', '.join(unrecorded)} with reference {shown}: not recorded")
    if differing:
        mismatch = f"reference {shown} was measured with {shape_text(ref, differing)}; this run has {shape_text(run, differing)}"
        if args.compare is None:
            return None, mismatch + "; name the profile's own run in benchmark_reference, or pass --compare"
        print(f"WARN: {mismatch}")
    return path, None


SUITE_CHECK_SECONDS = 5
SUITE_HALT_SECONDS = 60  # for a halted suite to write what it has


def wait_watched(process: subprocess.Popen, memory: MemoryWatch, halted: list[str], halt) -> int:
    """The suite's exit code. The watch halts on a breach by itself; that it still reports has
    to be asked, a halt from before the process existed has to be passed on, and a suite
    started from a background shell ignores the interrupt a halt sends."""
    if halted:
        process.send_signal(signal.SIGINT)
    interrupted = False
    halted_at = None
    while True:
        try:
            return process.wait(timeout=SUITE_CHECK_SECONDS)
        except subprocess.TimeoutExpired:
            if not halted:
                try:
                    memory.check()
                except BenchAbort as error:
                    halt(str(error))
            elif halted_at is None:
                halted_at = time.monotonic()
            elif time.monotonic() - halted_at > SUITE_HALT_SECONDS:
                process.terminate()
        except KeyboardInterrupt:
            if interrupted:
                raise
            interrupted = True
            halt("interrupted")


def suite_energy(output: Path, windows: Path, memory: MemoryWatch) -> dict:
    """The suite's energy per token; a failure here is recorded and never fails the run."""
    try:
        return energy.measure(output, energy.read_windows(windows), memory.power_samples(),
                              sonar.module("stats").describe)
    except Exception as error:  # noqa: BLE001 - an extra reading beside the suite's own results
        print(f"WARN: energy per token not measured: {type(error).__name__}: {error}")
        return {}


def bench_suite(args: argparse.Namespace, cluster: dict, nodes: dict, config_name: str, config_path: Path,
                fan_control: bool) -> int:
    """Run a Sonar suite (config/suites/<name>.json, a Sonar built-in, or a JSON file) on the
    live service under every bench's conditions: the nodes cooled, the fan performance curve
    running, memory and temperatures watched (a breach stops the run), and the deployment's
    identity stored in the run's suite.json. conditions.json beside it records the rest."""
    if sonar.legacy_contract_problem():
        print(f"ERROR: {sonar.legacy_contract_problem()}")
        return SUITE_REFUSED
    try:
        sonar_suite = sonar.module("suite")
        definition = sonar.load_suite(args.suite)
    except sonar.SonarUnavailable as error:
        print(f"ERROR: {error}")
        return SUITE_REFUSED
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}")
        return SUITE_REFUSED
    if sonar_suite.needs_dev_rpc(definition) and cluster.get("environment", {}).get("VLLM_SERVER_DEV_MODE") != "1":
        print(f"ERROR: suite {definition['name']} times the engine grid, which needs the dev-mode collective RPC "
              "(VLLM_SERVER_DEV_MODE=1); production does not expose it, so run the suite on a development arm "
              "in a lab window")
        return SUITE_REFUSED
    digest = sonar_suite.digest(definition)
    reference_path, refusal = suite_reference(args, cluster, nodes, definition, digest)
    if refusal:
        print(f"ERROR: {refusal}")
        return SUITE_REFUSED
    head = next(node for node in nodes["nodes"] if node["head"])
    base = (args.url or f"http://{head['management_ip']}:{serve_arg(cluster, '--port')}").rstrip("/")
    identity = bench_identity(cluster, nodes, config_name, config_path)
    for warning in identity["live_warnings"]:
        print(f"WARN: {warning}")
    if identity["live_problems"]:
        for problem in identity["live_problems"]:
            print(f"ERROR: {problem}")
        if not args.allow_mismatch:
            print("refusing to benchmark a cluster that differs from its configuration")
            return SUITE_REFUSED
    output = Path(args.output) if args.output else ROOT / "results/private/suites" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    conditions: dict = {"cooling": None, "fan_curve": [], "energy": {}}
    halted: list[str] = []
    child: dict[str, subprocess.Popen] = {}

    def halt(reason: str) -> None:
        if halted:
            return
        halted.append(reason)
        print(f"HALT: {reason}", flush=True)
        if "process" in child and child["process"].poll() is None:
            child["process"].send_signal(signal.SIGINT)

    memory = MemoryWatch(nodes, float(cluster["host"]["memguard_gib"]) + 1, halt)
    code = SUITE_REFUSED
    try:
        try:
            conditions["cooling"] = cool_nodes(nodes, nodes["nodes"], args.cool_below, args.cool_timeout,
                                               fan_control=fan_control)
        except RuntimeError as error:
            print(f"ERROR: cooling failed: {error}")
            return SUITE_REFUSED
        conditions["fan_curve"] = start_fan_curve(nodes, nodes["nodes"], fan_control=fan_control)
        missing_curve = fan_curve_problems(conditions["fan_curve"])
        if missing_curve:
            if not args.allow_mismatch and fan_curve_failed(conditions["fan_curve"]):
                print("ERROR: the fan performance curve is not running everywhere: " + "; ".join(missing_curve))
                return SUITE_REFUSED
            for problem in missing_curve:
                print(f"WARN: {problem}", flush=True)
        try:
            memory.wait_ready()
        except BenchAbort as error:
            print(f"ERROR: {error}")
            return SUITE_REFUSED
        if halted:
            print("ERROR: halted before the suite started")
            return SUITE_REFUSED
        handle, metadata = tempfile.mkstemp(suffix=".json")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump({"identity": identity}, stream)
        argv = sonar.argv("suite", base, "--suite", sonar.suite_name(args.suite), "--out", str(output),
                          "--label", args.label or definition["name"], "--metadata", metadata)
        if args.corpus:
            argv += ["--corpus", args.corpus]
        print(f"benchmarking {base} ({config_name}) with suite {definition['name']} {digest[:12]}; writing {output}",
              flush=True)
        suite_env = sonar.environment()
        if args.cool_below > 0:
            suite_env["SPARK_BENCH_COOL"] = json.dumps({
                "cluster_config": config_name,
                "cool_below": args.cool_below,
                "cool_timeout": args.cool_timeout,
            })
        else:
            suite_env.pop("SPARK_BENCH_COOL", None)
        handle, windows = tempfile.mkstemp(suffix=".jsonl")
        os.close(handle)
        suite_env[sonar.WINDOWS_ENV] = windows
        try:
            child["process"] = subprocess.Popen(argv, cwd=ROOT, env=suite_env)
            returncode = wait_watched(child["process"], memory, halted, halt)
            conditions["energy"] = suite_energy(output, Path(windows), memory)
        finally:
            os.unlink(metadata)
            os.unlink(windows)
        code = SUITE_FAILED if returncode or halted else 0
    finally:
        conditions["fan_stop_failures"] = stop_fan_curve(nodes, nodes["nodes"], conditions["fan_curve"])
        conditions["thermal"] = memory.thermal_summary()
        conditions["memory"] = memory.close()
        conditions["halted"] = halted[0] if halted else None
        if getattr(args, "cool_for_reboot", False):
            try:
                conditions["reboot_cooling"] = cool_for_reboot(
                    nodes,
                    nodes["nodes"],
                    args.cool_below,
                    args.cool_timeout,
                    min_cool_s=getattr(args, "cool_dwell", REBOOT_MIN_COOL_S),
                    fan_control=fan_control,
                )
            except RuntimeError as error:
                conditions["reboot_cooling_error"] = str(error)
        (output / "conditions.json").write_text(json.dumps(conditions, indent=1) + "\n", encoding="utf-8")
    for name, thermal in conditions["thermal"].items():
        if thermal.get("thermal_slowdown_ms"):
            print(f"FAIL: {name} spent {thermal['thermal_slowdown_ms']} ms in thermal slowdown; results are not comparable")
            code = code or SUITE_FAILED
    for failure in conditions["fan_stop_failures"]:
        print(f"WARN: {failure}")
    if conditions.get("reboot_cooling_error"):
        print(f"ERROR: reboot cooling failed: {conditions['reboot_cooling_error']}")
        code = code or SUITE_FAILED
    recorded = reference_path / "conditions.json" if reference_path else None
    reference_energy = json.loads(recorded.read_text()).get("energy") if recorded and recorded.is_file() else None
    for line in energy.lines(conditions["energy"], reference_energy):
        print(line)
    if reference_path:
        sonar.run("compare", str(reference_path), str(output))
        print(f"reference: {reference_path}")
    return code


def command_bench(args: argparse.Namespace) -> int:
    cluster, nodes, _ = configuration(args)
    # Read once: cooling and the fan curve, here and in a suite run, take this.
    fan_control = fan_control_enabled(cluster)
    config_path, config_name = cluster_config_path(args)
    if args.suite:
        return bench_suite(args, cluster, nodes, config_name, config_path, fan_control)
    try:
        matrix = sonar.module("matrix")
    except sonar.SonarUnavailable as error:
        raise SystemExit(f"ERROR: {error}") from error
    head = next(node for node in nodes["nodes"] if node["head"])
    base = (args.url or f"http://{head['management_ip']}:{serve_arg(cluster, '--port')}").rstrip("/")
    args.model = serve_arg(cluster, "--served-model-name")
    args.max_model_len = int(serve_arg(cluster, "--max-model-len"))
    args.reasoning_off = sonar.REASONING_OFF
    max_seqs = int(serve_arg(cluster, "--max-num-seqs") or 1)
    if args.concurrency is None:
        args.concurrency = [c for c in (1, 2, 4, 8, 16, 32) if c <= max_seqs]
    suites = matrix.prepare(args, max_seqs)
    floor_gib = float(cluster["host"]["memguard_gib"]) + 1

    reference_path = None
    if args.compare is None:
        reference_path, named = benchmark_reference(cluster)
        if is_suite_run(reference_path):
            # A shape released on a suite has no bench report to compare with;
            # bench --suite compares with its run.
            print(f"NOTE: benchmark_reference {cluster['benchmark_reference']} is a suite run; "
                  "this bench compares with nothing (bench --suite compares with it, or pass --compare PATH)")
            reference_path = None
        elif not reference_path.is_file():
            if named:
                raise SystemExit(f"benchmark_reference does not exist: {cluster['benchmark_reference']}")
            reference_path = None
    elif args.compare != "none":
        reference_path = Path(args.compare)
        if not reference_path.is_absolute():
            reference_path = ROOT / reference_path
        if not reference_path.is_file():
            raise SystemExit(f"reference does not exist: {args.compare}")
    reference = json.loads(reference_path.read_text(encoding="utf-8")) if reference_path else None
    report = json.loads(Path(args.report).read_text(encoding="utf-8")) if args.report else None

    if reference:
        # The run's shape: the report's own record, or the profile that doctor
        # --live holds the cluster to.
        run = bench_shape(report.get("identity") or {}) if report else profile_shape(cluster, nodes)
        ref = bench_shape(reference.get("identity") or {})
        differing, unrecorded = shape_differences(run, ref)
        shown = reference_path.relative_to(ROOT) if reference_path.is_relative_to(ROOT) else reference_path
        if unrecorded:
            print(f"WARN: cannot compare {', '.join(unrecorded)} with reference {shown}: not recorded")
        if differing:
            mismatch = (
                f"reference {shown} was measured with {shape_text(ref, differing)}; "
                f"this run has {shape_text(run, differing)}"
            )
            if args.compare is None:
                print(f"ERROR: {mismatch}")
                print(
                    "refusing to compare with a default reference of another shape; name the profile's own "
                    "run in benchmark_reference, or pass --compare PATH (or --compare none) explicitly"
                )
                return 1
            print(f"WARN: {mismatch}")

    if report:
        lines, regressions = bench_rows(report, reference, args.tolerance)
        print("\n".join(lines))
        if reference_path:
            print(f"reference: {reference_path}")
        for regression in regressions:
            print(f"FAIL: regression: {regression}")
        return 1 if regressions else 0

    identity = bench_identity(cluster, nodes, config_name, config_path)
    for warning in identity["live_warnings"]:
        print(f"WARN: {warning}")
    if identity["live_problems"]:
        for problem in identity["live_problems"]:
            print(f"ERROR: {problem}")
        if not args.allow_mismatch:
            print("refusing to benchmark a cluster that differs from its configuration")
            return 1
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output = Path(args.output) if args.output else ROOT / "results/private/bench" / stamp
    output.mkdir(parents=True, exist_ok=True)
    args.output_dir = output
    report_path = output / "bench.json"
    report = {
        "schema": BENCH_SCHEMA,
        "started_utc": stamp,
        "identity": identity,
        "workload": matrix.workload(args, base, suites, memory_floor_gib=floor_gib),
        "reference": str(reference_path.relative_to(ROOT)) if reference_path and reference_path.is_relative_to(ROOT) else (str(reference_path) if reference_path else None),
        "suites": {},
    }

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    print(f"benchmarking {base} ({config_name}); writing {report_path}", flush=True)
    bench = matrix.Sampler(base, guard=lambda halt: MemoryWatch(nodes, floor_gib, halt))

    def cool_phase(phase: str) -> list[dict]:
        try:
            records = cool_nodes(
                nodes, nodes["nodes"], args.cool_below, args.cool_timeout,
                fan_control=fan_control,
            )
        except RuntimeError as error:
            raise BenchAbort(f"cooling failed ({phase}): {error}") from error
        report.setdefault("between_cooling", []).append({"phase": phase, "records": records})
        save()
        return records

    bench.cool = cool_phase
    memory = bench.guard
    fan_failures: list[str] = []
    try:
        try:
            report["cooling"] = cool_nodes(nodes, nodes["nodes"], args.cool_below,
                                           args.cool_timeout, fan_control=fan_control)
        except RuntimeError as error:
            raise BenchAbort(f"cooling failed: {error}") from error
        report["fan_curve"] = start_fan_curve(nodes, nodes["nodes"], fan_control=fan_control)
        save()
        missing_curve = fan_curve_problems(report["fan_curve"])
        if missing_curve:
            if not args.allow_mismatch and fan_curve_failed(report["fan_curve"]):
                raise BenchAbort("the fan performance curve is not running everywhere: " + "; ".join(missing_curve))
            for problem in missing_curve:
                print(f"WARN: {problem}", flush=True)
        memory.wait_ready()
        matrix.run_suites(bench, args, suites, report, save)
    except (BenchAbort, matrix.Abort) as abort:
        report["aborted"] = str(abort)
    except OSError as error:
        bench.halt(str(error))
        report["aborted"] = f"API or telemetry error: {error}"
    except KeyboardInterrupt:
        bench.halt("interrupted")
        report["aborted"] = "interrupted"
    finally:
        fan_failures = stop_fan_curve(nodes, nodes["nodes"], report.get("fan_curve", []))
        report["thermal"] = memory.thermal_summary()
        report["memory"] = memory.close()
        report["discarded_samples"] = bench.discarded
        if getattr(args, "cool_for_reboot", False):
            try:
                report["reboot_cooling"] = cool_for_reboot(
                    nodes,
                    nodes["nodes"],
                    args.cool_below,
                    args.cool_timeout,
                    min_cool_s=getattr(args, "cool_dwell", REBOOT_MIN_COOL_S),
                    fan_control=fan_control,
                )
            except RuntimeError as error:
                report["reboot_cooling_error"] = str(error)
        report["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        save()

    lines, regressions = bench_rows(report, reference, args.tolerance)
    print("\n".join(lines))
    failures = matrix.failures(report)
    failures.extend(f"regression: {item}" for item in regressions)
    failures.extend(f"fan curve: {item}" for item in fan_failures)
    if report.get("reboot_cooling_error"):
        failures.append(f"reboot cooling: {report['reboot_cooling_error']}")
    if reference_path:
        print(f"reference: {report['reference']}")
    for failure in failures:
        print(f"FAIL: {failure}")
    print(f"report: {report_path}")
    return 1 if failures else 0
