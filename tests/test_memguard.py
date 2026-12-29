"""Host-independent behavioral tests for the fail-closed memory guard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MEMGUARD = ROOT / "scripts" / "memguard.sh"
MEMGUARD_START = ROOT / "scripts" / "memguard-start.sh"
import spark_ds41f as spark


class MemguardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.state = self.root / "state"
        self.actions = self.root / "actions"
        self.ready = self.root / "ready"
        self.evidence = self.root / "evidence"
        self.proc = self.root / "proc"
        self.proc.mkdir()
        self.meminfo = self.proc / "meminfo"
        self.inspect_count = self.root / "inspect_count"
        self._write_command(
            "docker",
            """#!/usr/bin/env bash
set -eu
case "$1" in
  inspect)
    if [[ -n "${FAKE_INSPECT_COUNT:-}" ]]; then
      count=$(cat "$FAKE_INSPECT_COUNT" 2>/dev/null || printf '0')
      printf '%s\n' "$((count + 1))" >"$FAKE_INSPECT_COUNT"
    fi
    state=$(cat "$FAKE_STATE")
    if [[ "$state" == absent ]]; then
      exit 1
    fi
    if [[ "$state" == true && -n "${FAKE_CONTAINER_PID:-}" && "$*" == *"State.Pid"* ]]; then
      printf 'true %s\n' "$FAKE_CONTAINER_PID"
    elif [[ "$state" == false && "$*" == *"State.ExitCode"* ]]; then
      printf 'false 0 %s false 2026-12-12T00:00:00Z sha256:abc\n' "${FAKE_EXIT_CODE:-0}"
    else
      printf '%s\n' "$state"
    fi
    ;;
  kill)
    printf 'kill %s\n' "$*" >>"$FAKE_ACTIONS"
    if [[ -n "${FAKE_KILL_FAILURES:-}" ]] && (($(grep -c '^kill ' "$FAKE_ACTIONS") <= FAKE_KILL_FAILURES)); then
      echo 'Error response from daemon: context deadline exceeded' >&2
      exit 1
    fi
    printf 'false\n' >"$FAKE_STATE"
    ;;
  logs)
    printf 'engine log line\n'
    ;;
  *)
    exit 2
    ;;
esac
""",
        )
        self._write_command(
            "logger",
            """#!/usr/bin/env bash
set -eu
[[ -z "${FAKE_LOGGER_FAILS:-}" ]] || exit 1
printf 'logger %s\n' "$*" >>"$FAKE_ACTIONS"
""",
        )
        self._write_command(
            "sleep",
            """#!/usr/bin/env bash
set -eu
state=$(cat "$FAKE_STATE")
if [[ -n "${FAKE_SLEEP_LIMIT:-}" ]]; then
  counter="$FAKE_STATE.sleeps"
  pauses=$(cat "$counter" 2>/dev/null || printf '0')
  pauses=$((pauses + 1))
  printf '%s\n' "$pauses" >"$counter"
  if [[ -n "${FAKE_MEM_SEQUENCE:-}" ]]; then
    IFS=',' read -r -a values <<<"$FAKE_MEM_SEQUENCE"
    index=$pauses
    if ((index >= ${#values[@]})); then
      index=$((${#values[@]} - 1))
    fi
    printf 'MemTotal:       131072000 kB\nMemAvailable:   %s kB\n' "$((values[index] * 1024 * 1024))" >"$MEMGUARD_MEMINFO_FILE"
  fi
  if ((pauses >= FAKE_SLEEP_LIMIT)); then
    printf 'false\n' >"$FAKE_STATE"
    if [[ -n "${FAKE_CONTAINER_PID:-}" ]]; then
      rm -rf "$MEMGUARD_PROC_DIR/$FAKE_CONTAINER_PID"
    fi
  fi
  exit 0
fi
case "$state" in
  absent) printf 'true\n' >"$FAKE_STATE" ;;
  true)
    printf 'false\n' >"$FAKE_STATE"
    if [[ -n "${FAKE_CONTAINER_PID:-}" ]]; then
      rm -rf "$MEMGUARD_PROC_DIR/$FAKE_CONTAINER_PID"
    fi
    ;;
esac
""",
        )
        self._write_command(
            "sudo",
            """#!/usr/bin/env bash
set -eu
printf 'sudo %s\n' "$*" >>"$FAKE_ACTIONS"
if [[ "$*" == "-n kill -KILL "* ]]; then
  rm -rf "$MEMGUARD_PROC_DIR/${!#}"
  printf 'false\n' >"$FAKE_STATE"
fi
if [[ "$*" == *" systemd-run "* ]]; then
  for argument in "$@"; do
    case "$argument" in
      --setenv=READY_FILE=*)
        ready=${argument#--setenv=READY_FILE=}
        : >"$ready"
        ;;
    esac
  done
fi
""",
        )

    def _write_command(self, name: str, body: str) -> None:
        command = self.bin / name
        command.write_text(body, encoding="utf-8")
        command.chmod(0o755)

    def _run(
        self,
        *,
        state: str,
        available_gib: int,
        wait_seconds: int,
        phase: str = "startup",
        available_kib: int | None = None,
        warn_gib: int | None = None,
        mem_sequence: list[int] | None = None,
        sleep_limit: int | None = None,
        container_pid: int | None = None,
        **fakes: str,
    ) -> subprocess.CompletedProcess[str]:
        """Run the guard. ``mem_sequence`` gives MemAvailable (GiB) sample by sample, the
        last value repeating; ``sleep_limit`` stops the container after that many pauses."""
        self.state.write_text(f"{state}\n", encoding="utf-8")
        if self.inspect_count.exists():
            self.inspect_count.unlink()
        initial_kib = (
            mem_sequence[0] * 1024 * 1024
            if mem_sequence is not None
            else (available_kib if available_kib is not None else available_gib * 1024 * 1024)
        )
        self.meminfo.write_text(
            f"MemTotal:       131072000 kB\nMemAvailable:   {initial_kib} kB\n",
            encoding="utf-8",
        )
        environment = os.environ.copy()
        environment.update(
            {
                "PATH": f"{self.bin}:{environment['PATH']}",
                "CONTAINER_NAME": "candidate",
                "THRESHOLD_GIB": "5",
                "INTERVAL": "0.25",
                "MEMGUARD_PHASE": phase,
                "WAIT_FOR_CONTAINER_SECONDS": str(wait_seconds),
                "READY_FILE": str(self.ready),
                "MEMGUARD_EVIDENCE_DIR": str(self.evidence),
                "MEMGUARD_PROC_DIR": str(self.proc),
                "MEMGUARD_MEMINFO_FILE": str(self.meminfo),
                "FAKE_STATE": str(self.state),
                "FAKE_ACTIONS": str(self.actions),
                "FAKE_INSPECT_COUNT": str(self.inspect_count),
            }
        )
        environment.update(fakes)
        if container_pid is not None:
            pid_dir = self.proc / str(container_pid)
            pid_dir.mkdir(exist_ok=True)
            # 22-field /proc/<pid>/stat line with field 22 (starttime) = 123456
            stat_fields = " ".join(["S"] + ["0"] * 18 + ["123456", "0"])
            (pid_dir / "stat").write_text(f"{container_pid} (vllm worker) {stat_fields}\n", encoding="utf-8")
            environment["FAKE_CONTAINER_PID"] = str(container_pid)
        if warn_gib is not None:
            environment["MEMGUARD_WARN_GIB"] = str(warn_gib)
        if mem_sequence is not None:
            environment["FAKE_MEM_SEQUENCE"] = ",".join(str(value) for value in mem_sequence)
        if sleep_limit is not None:
            environment["FAKE_SLEEP_LIMIT"] = str(sleep_limit)
        return subprocess.run(
            [str(MEMGUARD)],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )

    def test_prelaunch_guard_is_ready_before_container_and_tracks_its_lifetime(
        self,
    ) -> None:
        result = self._run(state="absent", available_gib=16, wait_seconds=120)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.ready.exists())
        self.assertFalse(self.actions.exists())

    def test_running_container_is_killed_immediately_below_threshold(self) -> None:
        result = self._run(state="true", available_gib=4, wait_seconds=0)

        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.ready.exists())
        self.assertIn("kill kill --signal KILL candidate", self.actions.read_text())

    def test_a_log_that_cannot_be_written_does_not_save_the_container(self) -> None:
        self._run(state="true", available_gib=4, wait_seconds=0, FAKE_LOGGER_FAILS="1")
        self.assertIn("kill kill --signal KILL candidate", self.actions.read_text())
        # MemAvailable gone from meminfo.
        self.actions.unlink()
        self._write_command("sleep", "#!/bin/sh\nexit 0\n")
        meminfo = self.proc / "unreadable"
        meminfo.write_text("MemTotal: 1 kB\n")
        self._run(state="true", available_gib=16, wait_seconds=0, FAKE_LOGGER_FAILS="1",
                  MEMGUARD_MEMINFO_FILE=str(meminfo))
        self.assertIn("kill kill --signal KILL candidate", self.actions.read_text())

    def test_a_steady_kill_reports_the_lost_engine_and_a_startup_kill_does_not(self) -> None:
        # orphan_watch.confirm_guard matches this line whole before it stops the other ranks.
        line = ("unexpected exit of candidate during steady serving (container exit=137) oom=false "
                "finished=2026-12-12T00:00:00Z image_id=sha256:abc")
        result = self._run(state="true", available_gib=4, wait_seconds=0, phase="steady", FAKE_EXIT_CODE="137")
        self.assertEqual(result.returncode, 1)
        self.assertIn(line, result.stderr.splitlines())
        actions = self.actions.read_text()
        self.assertLess(actions.index("killing candidate during steady"), actions.index(line))
        self.assertLess(actions.index(line), actions.index("evidence for the kill"))
        result = self._run(state="true", available_gib=4, wait_seconds=0, FAKE_EXIT_CODE="137")
        self.assertNotIn("unexpected exit", result.stderr)

    def test_the_kill_comes_before_its_message(self) -> None:
        self._run(state="true", available_gib=4, wait_seconds=0)
        actions = self.actions.read_text()
        self.assertLess(actions.index("kill kill --signal KILL"), actions.index("killing candidate"))

    def test_a_docker_that_refuses_is_followed_by_a_kill_of_the_main_process(self) -> None:
        result = self._run(state="true", available_gib=4, wait_seconds=0, container_pid=4242, FAKE_KILL_FAILURES="9")
        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text().splitlines()
        self.assertEqual(actions[:2], ["kill kill --signal KILL candidate", "sudo -n kill -KILL 4242"])
        self.assertIn("killing candidate during startup", actions[2])

    def test_the_guard_stays_until_the_container_is_gone(self) -> None:
        self._write_command("sleep", "#!/bin/sh\nexit 0\n")
        result = self._run(state="true", available_gib=4, wait_seconds=0, FAKE_KILL_FAILURES="4")
        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text()
        self.assertEqual(actions.count("kill kill --signal KILL"), 5)
        self.assertEqual(actions.count("could not kill candidate, trying again"), 1)
        self.assertEqual(actions.count("logger -t spark-memguard killing candidate"), 1)

    def test_a_sample_short_by_1344_kib_kills_at_once(self) -> None:
        # A fixed line: one sample, however close, kills (#410's 1.3 MiB miss still kills).
        result = self._run(state="true", available_gib=0, available_kib=5 * 1024 * 1024 - 1344,
                           wait_seconds=0, phase="steady")

        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertIn("kill kill --signal KILL candidate", actions)
        self.assertIn("killing candidate during steady: MemAvailable 5241536 KiB below 5242880 KiB "
                      "(short by 1344 KiB)", actions)

    def test_the_warn_line_never_delays_the_kill(self) -> None:
        # Warned at 6 GiB, then the first sample below 5 GiB kills: no second sample is read.
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                           warn_gib=8, mem_sequence=[6, 4, 16, 16], sleep_limit=10)

        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertEqual(actions.count("kill kill --signal KILL candidate"), 1)
        self.assertEqual(actions.count("low headroom on candidate during steady"), 1)
        self.assertIn("killing candidate during steady: MemAvailable 4194304 KiB below 5242880 KiB "
                      "(short by 1048576 KiB); warn line 8388608 KiB", actions)
        self.assertEqual(Path(f"{self.state}.sleeps").read_text(encoding="utf-8").strip(), "1")
        # A first sample below the kill line kills before any warning.
        self.actions.unlink()
        Path(f"{self.state}.sleeps").unlink()
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                           warn_gib=8, mem_sequence=[4, 16], sleep_limit=10)
        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertIn("kill kill --signal KILL candidate", actions)
        self.assertNotIn("low headroom", actions)

    def test_a_drop_past_both_lines_in_one_interval_says_why_there_was_no_warning(self) -> None:
        # #628's ring: flat well above the warn line, then one interval below the kill line.
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                           warn_gib=8, mem_sequence=[16, 16, 4], sleep_limit=10)

        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertNotIn("low headroom", actions)
        self.assertIn("(short by 1048576 KiB); warn line 8388608 KiB; previous sample 16777216 KiB ",
                      actions)
        self.assertIn("(down 12582912 KiB); no warning: it fell from above the warn line to below the "
                      "kill line between two samples", actions)

    def test_a_warned_kill_names_no_missing_warning(self) -> None:
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                           warn_gib=8, mem_sequence=[6, 4], sleep_limit=10)

        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertIn("low headroom on candidate during steady", actions)
        self.assertIn("previous sample 6291456 KiB", actions)
        self.assertNotIn("no warning", actions)

    def test_a_kill_saves_the_evidence_docker_rm_would_destroy(self) -> None:
        result = self._run(state="true", available_gib=4, wait_seconds=0, phase="steady")

        self.assertEqual(result.returncode, 1)
        saved = list(self.evidence.glob("candidate-*"))
        self.assertEqual(len(saved), 1)
        self.assertEqual({path.name for path in saved[0].iterdir()},
                         {"meminfo.txt", "ps-rss.txt", "inspect.json", "container.log"})
        if Path("/usr/bin/timeout").exists() or Path("/bin/timeout").exists():
            self.assertEqual((saved[0] / "container.log").read_text(encoding="utf-8"),
                             "engine log line\n")
        actions = self.actions.read_text(encoding="utf-8")
        self.assertLess(actions.index("kill kill --signal KILL candidate"),
                        actions.index(f"evidence for the kill of candidate: {saved[0]}"))

    def test_prelaunch_guard_rejects_low_memory_without_starting_container(
        self,
    ) -> None:
        result = self._run(state="absent", available_gib=4, wait_seconds=120)

        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.ready.exists())
        self.assertNotIn("kill --signal", self.actions.read_text())

    def _start(self, *arguments: str, container: str | None = None) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment.update(
            {
                "PATH": f"{self.bin}:{environment['PATH']}",
                "XDG_RUNTIME_DIR": str(self.root),
                "FAKE_ACTIONS": str(self.actions),
            }
        )
        if container is not None:  # the container's state, for the running mode's check
            self.state.write_text(f"{container}\n", encoding="utf-8")
            environment["FAKE_STATE"] = str(self.state)
        return subprocess.run(
            [str(MEMGUARD_START), *arguments],
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )

    def test_start_wrapper_confirms_protected_prelaunch_unit(self) -> None:
        # An arm overlay: the guard's settings come from the resolved configuration
        # (r6m's first boot failed to arm when the script read the arm's file).
        cluster = spark.read_cluster("experiments/2026-10-14-r6m/r6m-release.json")
        result = self._start(*spark.memguard_settings(cluster, "startup", "prelaunch"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mode prelaunch", result.stdout)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertIn("--property=OOMScoreAdjust=-1000", actions)
        self.assertIn("--property=MemoryMin=64M", actions)
        self.assertIn("--property=CPUWeight=1000", actions)
        if (os.cpu_count() or 0) >= 5:
            self.assertIn("--property=AllowedCPUs=0-4", actions)
        self.assertIn("--setenv=INTERVAL=0.25", actions)
        self.assertIn("--setenv=WAIT_FOR_CONTAINER_SECONDS=120", actions)
        self.assertIn("--setenv=CONTAINER_NAME=dsv41-karmic-kraken", actions)
        self.assertIn("--setenv=MEMGUARD_WARN_GIB=0", actions)
        self.assertIn("no warn line", result.stdout)

    def test_low_headroom_warns_once_per_crossing(self) -> None:
        # Kill line 5 GiB, warn line 8: two crossings below 8 log two lines, and nothing dies.
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                           warn_gib=8, mem_sequence=[6, 6, 16, 7, 6], sleep_limit=5)

        # The harness ends the run by simulating an unexpected container exit.
        self.assertEqual(result.returncode, 1, result.stderr)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertNotIn("kill --signal", actions)
        self.assertEqual(actions.count("low headroom on candidate during steady"), 2)
        self.assertIn("MemAvailable 6291456 KiB below the 8388608 KiB warn line (kill line 5242880 KiB)",
                      actions)

    def test_no_warn_line_only_reports_the_final_exit(self) -> None:
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                           mem_sequence=[6, 6], sleep_limit=2)

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(self.actions.read_text().splitlines(), [
            "logger -p daemon.err -t spark-memguard unexpected exit of candidate "
            "during steady serving (container exit=0) "
            "oom=false finished=2026-12-12T00:00:00Z image_id=sha256:abc"
        ])

    def test_warn_line_must_exceed_the_kill_line(self) -> None:
        for warn_gib in (5, 4):
            result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady",
                               warn_gib=warn_gib)
            self.assertEqual(result.returncode, 2)
            self.assertIn("MEMGUARD_WARN_GIB must exceed THRESHOLD_GIB", result.stderr)
        result = self._run(state="true", available_gib=16, wait_seconds=0, phase="steady", warn_gib="x")
        self.assertEqual(result.returncode, 2)
        self.assertIn("MEMGUARD_WARN_GIB must be a non-negative integer", result.stderr)

    def test_start_wrapper_passes_the_steady_warn_line(self) -> None:
        cluster = spark.read_cluster("experiments/2026-10-14-r6m/r6m-release.json")
        cluster["host"]["memguard_warn_gib"] = 4

        steady = self._start(*spark.memguard_settings(cluster, "steady"), container="true")
        self.assertEqual(steady.returncode, 0, steady.stderr)
        self.assertIn("warn line 4 GiB", steady.stdout)
        self.assertIn("--setenv=MEMGUARD_WARN_GIB=4", self.actions.read_text(encoding="utf-8"))
        # The startup guard runs at the launch line (5 GiB), above a 4 GiB warn line: it gets none.
        self.assertEqual(spark.memguard_settings(cluster, "startup", "prelaunch")[-1], "0")
        startup = self._start(*spark.memguard_settings(cluster, "startup", "prelaunch")[:-1], "4")
        self.assertEqual(startup.returncode, 2)
        self.assertIn("valid only for the steady memguard", startup.stderr)

    def test_doctor_validates_the_warn_line(self) -> None:
        nodes = json.loads((ROOT / "config/nodes.example.json").read_text(encoding="utf-8"))
        lock = spark.read_json("upstreams.lock.json")

        def findings(warn_gib):
            cluster = spark.read_cluster("config/cluster.json", "tp3-triangle")
            if warn_gib is not None:
                cluster["host"]["memguard_warn_gib"] = warn_gib
            with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
                return [f for f in spark.local_doctor(cluster, nodes, lock) if "memguard_warn_gib" in f]

        self.assertEqual(findings(None), [])  # absent: no warn line
        self.assertEqual(findings(0), [])
        self.assertEqual(findings(4), [])
        self.assertEqual(findings(3), ["host.memguard_warn_gib must exceed host.memguard_gib"])
        for bad in (-1, 4.5, True, "4"):
            self.assertEqual(findings(bad), ["host.memguard_warn_gib must be a non-negative integer"], bad)

    def test_doctor_refuses_a_start_without_defragmentation(self) -> None:
        nodes = json.loads((ROOT / "config/nodes.example.json").read_text(encoding="utf-8"))
        lock = spark.read_json("upstreams.lock.json")

        def findings(value):
            cluster = spark.read_cluster("config/cluster.json", "tp3-triangle")
            if value is not None:
                cluster["host"]["defragment_before_start"] = value
            with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
                return [f for f in spark.local_doctor(cluster, nodes, lock) if "defragment_before_start" in f]

        for good in (None, True):
            self.assertEqual(findings(good), [], good)
        for bad in (False, 0, 1, "true"):
            self.assertEqual(findings(bad), ["host.defragment_before_start can only be true: every start "
                                             "defragments; drop the setting"], bad)

    def test_doctor_refuses_a_container_key_nothing_reads(self) -> None:
        nodes = json.loads((ROOT / "config/nodes.example.json").read_text(encoding="utf-8"))
        lock = spark.read_json("upstreams.lock.json")
        cluster = spark.read_cluster("config/cluster.json", "tp3-triangle")
        with mock.patch.object(spark, "tracked_secret_problems", return_value=[]):
            self.assertEqual([f for f in spark.local_doctor(cluster, nodes, lock) if f.startswith("container.")], [])
            cluster["container"]["extra_mounts"] = [{"source": "a", "target": "/b", "read_only": True}]
            findings = [f for f in spark.local_doctor(cluster, nodes, lock) if f.startswith("container.")]
        self.assertEqual(len(findings), 1)
        self.assertIn("container.extra_mounts is not a container setting", findings[0])
        self.assertIn("container.mounts", findings[0])

    def test_start_wrapper_refuses_a_config_path(self) -> None:
        result = self._start("config/cluster.json", "startup", "prelaunch")

        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)
        self.assertFalse(self.actions.exists())

    def test_steady_settings_have_no_container_wait(self) -> None:
        cluster = spark.read_cluster("experiments/2026-10-14-r6m/r6m-release.json")
        name, phase, gib, interval, wait, mode, warn = spark.memguard_settings(cluster, "steady")
        self.assertEqual((name, phase, wait), ("dsv41-karmic-kraken", "steady", "0"))
        self.assertEqual(gib, str(cluster["host"]["memguard_gib"]))
        self.assertEqual(interval, str(cluster["host"]["memguard_interval_seconds"]))
        self.assertEqual((mode, warn), ("running", "0"))  # no warn line unless the host sets one

    def test_cached_pid_polls_proc_without_repeat_docker_inspect(self) -> None:
        # Five steady polls with a live container PID call docker inspect only twice:
        # once to cache the PID, and once to confirm exit after /proc/<pid>/stat disappears.
        result = self._run(
            state="true",
            available_gib=16,
            wait_seconds=0,
            phase="steady",
            mem_sequence=[16, 16, 16, 16, 16],
            sleep_limit=5,
            container_pid=4242,
        )

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("unexpected exit of candidate during steady serving (container exit=0)", result.stderr)
        self.assertEqual(self.inspect_count.read_text(encoding="utf-8").strip(), "2")

    def test_steady_exit_preserves_nonzero_code_without_a_kill(self) -> None:
        with mock.patch.dict(os.environ, FAKE_EXIT_CODE="137"):
            result = self._run(state="true", available_gib=16, wait_seconds=0,
                               phase="steady", sleep_limit=1, container_pid=4242)
        self.assertEqual(result.returncode, 1)
        self.assertIn("container exit=137", result.stderr)
        self.assertNotIn("kill --signal", self.actions.read_text())

    def test_transient_unreadable_meminfo_retries_before_failing_closed(self) -> None:
        # An empty /proc/meminfo read under compaction pressure should retry before killing.
        self._write_command(
            "sleep",
            """#!/usr/bin/env bash
set -eu
counter="$FAKE_STATE.sleeps"
pauses=$(cat "$counter" 2>/dev/null || printf '0')
pauses=$((pauses + 1))
printf '%s\n' "$pauses" >"$counter"
if ((pauses == 1)); then
  printf 'MemTotal:       131072000 kB\nMemAvailable:   16777216 kB\n' >"$MEMGUARD_MEMINFO_FILE"
else
  printf 'false\n' >"$FAKE_STATE"
fi
""",
        )
        self.state.write_text("true\n", encoding="utf-8")
        self.meminfo.write_text("", encoding="utf-8")
        environment = os.environ.copy()
        environment.update(
            {
                "PATH": f"{self.bin}:{environment['PATH']}",
                "CONTAINER_NAME": "candidate",
                "THRESHOLD_GIB": "5",
                "INTERVAL": "0.25",
                "MEMGUARD_PHASE": "startup",
                "WAIT_FOR_CONTAINER_SECONDS": "0",
                "READY_FILE": str(self.ready),
                "MEMGUARD_EVIDENCE_DIR": str(self.evidence),
                "MEMGUARD_PROC_DIR": str(self.proc),
                "MEMGUARD_MEMINFO_FILE": str(self.meminfo),
                "FAKE_STATE": str(self.state),
                "FAKE_ACTIONS": str(self.actions),
                "FAKE_INSPECT_COUNT": str(self.inspect_count),
            }
        )
        result = subprocess.run(
            [str(MEMGUARD)],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.ready.exists())
        self.assertFalse(self.actions.exists())

    def test_persistent_unreadable_meminfo_still_fails_closed(self) -> None:
        # Three consecutive unreadable /proc/meminfo attempts must still fail closed.
        self._write_command("sleep", "#!/usr/bin/env bash\nexit 0\n")
        self.state.write_text("true\n", encoding="utf-8")
        self.meminfo.write_text("", encoding="utf-8")
        environment = os.environ.copy()
        environment.update(
            {
                "PATH": f"{self.bin}:{environment['PATH']}",
                "CONTAINER_NAME": "candidate",
                "THRESHOLD_GIB": "5",
                "INTERVAL": "0.25",
                "MEMGUARD_PHASE": "startup",
                "WAIT_FOR_CONTAINER_SECONDS": "0",
                "READY_FILE": str(self.ready),
                "MEMGUARD_EVIDENCE_DIR": str(self.evidence),
                "MEMGUARD_PROC_DIR": str(self.proc),
                "MEMGUARD_MEMINFO_FILE": str(self.meminfo),
                "FAKE_STATE": str(self.state),
                "FAKE_ACTIONS": str(self.actions),
                "FAKE_INSPECT_COUNT": str(self.inspect_count),
            }
        )
        result = subprocess.run(
            [str(MEMGUARD)],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        self.assertEqual(result.returncode, 1)
        actions = self.actions.read_text(encoding="utf-8")
        self.assertIn("cannot read MemAvailable during startup; failing closed", actions)
        self.assertIn("kill kill --signal KILL candidate", actions)


if __name__ == "__main__":
    unittest.main()
