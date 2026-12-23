"""Cooling must restore the normal fan policy before a measurement can start."""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark


def setUpModule() -> None:
    # Not ``tests.cluster_lock_fakes``: the runtime package has a ``tests`` of its own.
    if str(ROOT / "tests") not in sys.path:
        sys.path.append(str(ROOT / "tests"))
    from cluster_lock_fakes import use_free_lock

    use_free_lock()


class CoolingTest(unittest.TestCase):
    def test_intentional_restart_recovers_an_exhausted_start_budget(self):
        state = {"blocked": True, "active": False}

        def systemctl(nodes, node, *command):
            if "reset-failed" in command:
                state["blocked"] = False
            elif "start" in command:
                state["active"] = not state["blocked"]
                return subprocess.CompletedProcess(command, 0 if state["active"] else 1)
            elif "is-active" in command:
                return subprocess.CompletedProcess(command, 0 if state["active"] else 3)
            return subprocess.CompletedProcess(command, 0)

        with patch.object(spark, "run_ssh", side_effect=systemctl):
            result = spark.restore_fan_control({}, {}, {"service": True, "floor": True})
        self.assertEqual(result, spark.FAN_SERVICE)
        self.assertTrue(state["active"])

    def test_successful_start_does_not_hide_a_failed_daemon(self):
        def systemctl(nodes, node, *command):
            return subprocess.CompletedProcess(command, 3 if "is-active" in command else 0)

        with patch.object(spark, "run_ssh", side_effect=systemctl):
            result = spark.restore_fan_control({}, {}, {"service": True, "floor": True})
        self.assertTrue(result.startswith("FAILED"))

    def test_failed_restore_aborts_even_after_temperatures_fall(self):
        with patch.object(spark, "hottest_zone_c", side_effect=[60.0, 50.0]), \
             patch.object(spark, "take_fan_control", return_value={"service": True, "floor": True}), \
             patch.object(spark, "restore_fan_control", return_value="FAILED: service"), \
             patch.object(spark.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()) as progress:
            with self.assertRaisesRegex(RuntimeError, "cannot restore fan control"):
                spark.cool_nodes({}, [{"name": "node"}], 55, 60)
        self.assertIn("every node at fan floor 12", progress.getvalue())

    def test_failed_take_still_restores_the_original_control(self):
        with patch.object(spark, "hottest_zone_c", return_value=60.0), \
             patch.object(spark, "take_fan_control", return_value={"service": True, "floor": False}), \
             patch.object(spark, "restore_fan_control", return_value=spark.FAN_SERVICE) as restore, \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "cannot select maximum fan floor"):
                spark.cool_nodes({}, [{"name": "node"}], 55, 60)
        restore.assert_called_once()

    def test_parse_reboot_thermal_fan_and_fan_is_low_contract(self):
        idle = spark.parse_reboot_thermal_fan(
            "temp_mc=43200\nservice=0\nfloor=0\nfan1=2700\nfan2=4185\n"
        )
        self.assertEqual(
            idle,
            {
                "temp_c": 43.2,
                "service_active": False,
                "floor_state": 0,
                "fan1_rpm": 2700,
                "fan2_rpm": 4185,
            },
        )
        self.assertTrue(spark.fan_is_low(idle))

        # Elevated RPM (e.g. EC hysteresis still spinning down after a run) is not low.
        spinning = {**idle, "fan1_rpm": 4680, "fan2_rpm": 5900}
        self.assertFalse(spark.fan_is_low(spinning))

        # Non-zero floor or running performance-curve daemon is not low.
        self.assertFalse(spark.fan_is_low({**idle, "floor_state": 3}))
        self.assertFalse(spark.fan_is_low({**idle, "service_active": True}))

        # A latched 0 RPM stopped-fan fault must fail closed.
        self.assertFalse(spark.fan_is_low({**idle, "fan1_rpm": 0}))
        self.assertFalse(spark.fan_is_low({**idle, "fan2_rpm": 0}))

        # Unprovisioned host without dgx_ec_fan telemetry relies on temperature + dwell.
        passive = spark.parse_reboot_thermal_fan(
            "temp_mc=45100\nservice=0\nfloor=\nfan1=\nfan2=\n"
        )
        self.assertEqual(
            passive,
            {
                "temp_c": 45.1,
                "service_active": False,
                "floor_state": None,
                "fan1_rpm": None,
                "fan2_rpm": None,
            },
        )
        self.assertTrue(spark.fan_is_low(passive))

        # Missing or out-of-range thermal zone fails closed.
        self.assertIsNone(spark.parse_reboot_thermal_fan("temp_mc=\nservice=0\nfloor=0\n"))
        self.assertIsNone(spark.parse_reboot_thermal_fan("temp_mc=0\nservice=0\nfloor=0\n"))
        self.assertIsNone(spark.parse_reboot_thermal_fan("temp_mc=45000\nservice=0\nfan1=bad\n"))

    def test_cool_for_reboot_requires_both_min_dwell_and_fan_low_state(self):
        now = [100.0]
        sleeps = []

        def fake_monotonic():
            return now[0]

        def fake_sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds

        # Node starts hot (72 C, floor 12, fans 8800/13100), cools below 48 C at +30s,
        # drops to automatic floor=0, fans stay high from EC hysteresis until +95s,
        # and even after fans reach 2700/4185 at +95s, cool_for_reboot still waits
        # until full 120s min_cool_s has elapsed!
        def sample_for_time():
            elapsed = now[0] - 100.0
            if elapsed < 30.0:
                return {"temp_c": 72.0 - elapsed, "service_active": True, "floor_state": 12, "fan1_rpm": 8800, "fan2_rpm": 13100}
            if elapsed < 95.0:
                return {"temp_c": 45.0, "service_active": False, "floor_state": 0, "fan1_rpm": 5200, "fan2_rpm": 7600}
            return {"temp_c": 43.5, "service_active": False, "floor_state": 0, "fan1_rpm": 2745, "fan2_rpm": 4185}

        with patch.object(spark.time, "monotonic", side_effect=fake_monotonic), \
             patch.object(spark.time, "sleep", side_effect=fake_sleep), \
             patch.object(spark, "node_reboot_thermal_fan", side_effect=lambda nodes, node: sample_for_time()), \
             patch.object(spark, "take_fan_control", return_value={"service": True, "floor": True}) as take_fc, \
             patch.object(spark, "prepare_fan_for_reboot", return_value="automatic") as prep_fc, \
             contextlib.redirect_stdout(io.StringIO()):
            records = spark.cool_for_reboot(
                {}, [{"name": "dgx1"}], below_c=49.0, timeout_s=600.0, min_cool_s=120.0, poll_s=10.0
            )

        self.assertEqual(len(records), 1)
        self.assertGreaterEqual(now[0] - 100.0, 120.0)
        self.assertTrue(records[0]["fan_low"])
        self.assertEqual(records[0]["fan1_rpm"], 2745)
        self.assertEqual(records[0]["prepared"], "automatic")
        take_fc.assert_called_once()
        prep_fc.assert_called_once()

    def test_cool_for_reboot_waits_past_120s_when_fans_are_still_elevated(self):
        now = [0.0]

        def fake_monotonic():
            return now[0]

        def fake_sleep(seconds):
            now[0] += seconds

        # Temperature is already 44 C and 120s elapses, but EC hysteresis keeps fan1 at 4800 RPM until 150s.
        def sample_for_time():
            if now[0] < 150.0:
                return {"temp_c": 44.0, "service_active": False, "floor_state": 0, "fan1_rpm": 4800, "fan2_rpm": 6200}
            return {"temp_c": 43.0, "service_active": False, "floor_state": 0, "fan1_rpm": 2700, "fan2_rpm": 4185}

        with patch.object(spark.time, "monotonic", side_effect=fake_monotonic), \
             patch.object(spark.time, "sleep", side_effect=fake_sleep), \
             patch.object(spark, "node_reboot_thermal_fan", side_effect=lambda nodes, node: sample_for_time()), \
             patch.object(spark, "prepare_fan_for_reboot", return_value="automatic"), \
             contextlib.redirect_stdout(io.StringIO()):
            records = spark.cool_for_reboot(
                {}, [{"name": "dgx1"}], below_c=49.0, timeout_s=600.0, min_cool_s=120.0, poll_s=15.0
            )

        self.assertEqual(now[0], 150.0)
        self.assertTrue(records[0]["fan_low"])

    def test_cool_for_reboot_fails_closed_on_passive_node_timeout(self):
        now = [0.0]

        with patch.object(spark.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(spark.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)), \
             patch.object(
                 spark,
                 "node_reboot_thermal_fan",
                 return_value={"temp_c": 56.0, "service_active": False, "floor_state": None, "fan1_rpm": None, "fan2_rpm": None},
             ), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "nodes not cool and fan-low for reboot"):
                spark.cool_for_reboot(
                    {}, [{"name": "sp4"}], below_c=49.0, timeout_s=60.0, min_cool_s=30.0, poll_s=15.0, fan_control=False
                )

    def test_cluster_reboot_refuses_running_container_without_stop_and_runs_cooldown_before_reboot(self):
        import argparse

        cluster_cfg = {
            "container": {"name": "spark-ds41f", "image": "spark-ds41f:test"},
            "host": {"fan_control": True},
            "serve_args": ["--nnodes", "2", "--tensor-parallel-size", "2"],
        }
        nodes_cfg = {
            "nodes": [
                {"name": "dgx1", "head": True, "rank": 0, "management_ip": "10.0.1.71"},
                {"name": "dgx2", "head": False, "rank": 1, "management_ip": "10.0.1.72"},
            ]
        }
        running_survey = [
            (
                {
                    "boot_id": "boot-old-1",
                    "running": [("spark-ds41f", "config/cluster.json")],
                    "docker_error": None,
                    "thermal_fan": {"temp_c": 61.0, "service_active": True, "floor_state": 8, "fan1_rpm": 8100, "fan2_rpm": 9000},
                },
                None,
            ),
            (
                {
                    "boot_id": "boot-old-2",
                    "running": [("spark-ds41f", "config/cluster.json")],
                    "docker_error": None,
                    "thermal_fan": {"temp_c": 59.0, "service_active": True, "floor_state": 8, "fan1_rpm": 8000, "fan2_rpm": 9000},
                },
                None,
            ),
        ]
        stopped_survey = [
            ({**item[0], "running": []}, None) for item in running_survey
        ]
        events = []

        def fake_cool(*args, **kwargs):
            events.append("cool_for_reboot")
            return []

        def fake_ssh(nodes, node, *cmd, timeout=None):
            joined = " ".join(cmd)
            if "systemctl reboot" in joined:
                events.append(f"reboot:{node['name']}")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if "docker inspect" in joined:
                return subprocess.CompletedProcess(cmd, 0, "{}", "")
            if "docker stop" in joined:
                events.append(f"stop:{node['name']}")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        def fake_wait(nodes, targets, prev_ids, timeout_s):
            events.append("wait_for_rebooted_nodes")
            return {"dgx1": "boot-new-1", "dgx2": "boot-new-2"}

        args_refuse = argparse.Namespace(
            cluster_config="config/cluster.json",
            shape=None,
            stop=False,
            remove=False,
            cool_below=49.0,
            cool_dwell=120.0,
            cool_timeout=900.0,
            boot_timeout=600.0,
            apply=True,
        )
        with patch.object(spark, "configuration", return_value=(cluster_cfg, nodes_cfg, {})), \
             patch.object(spark, "cluster_config_path", return_value=(ROOT / "config/cluster.json", "config/cluster.json")), \
             patch.object(spark, "expected_command", return_value=["vllm", "--nnodes", "2", "--tensor-parallel-size", "2"]), \
             patch.object(spark, "live_engine", return_value={"running": True, "shape": {"nodes": "2", "tp": "2", "pp": "1"}, "image": "img", "profile": "config/cluster.json"}), \
             patch.object(spark, "survey_reboot_nodes", return_value=running_survey), \
             patch.object(spark, "local_boot_id", return_value="laptop-boot"), \
             patch.object(spark, "local_host_aliases", return_value={"macbook"}), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()) as err_out:
            rc = spark.command_cluster_reboot(args_refuse)
        self.assertEqual(rc, 1)
        self.assertIn("pass --stop", err_out.getvalue())
        self.assertEqual(events, [])

        args_apply = argparse.Namespace(**{**vars(args_refuse), "stop": True})
        with patch.object(spark, "configuration", return_value=(cluster_cfg, nodes_cfg, {})), \
             patch.object(spark, "cluster_config_path", return_value=(ROOT / "config/cluster.json", "config/cluster.json")), \
             patch.object(spark, "expected_command", return_value=["vllm", "--nnodes", "2", "--tensor-parallel-size", "2"]), \
             patch.object(spark, "live_engine", return_value={"running": True, "shape": {"nodes": "2", "tp": "2", "pp": "1"}, "image": "img", "profile": "config/cluster.json"}), \
             patch.object(spark, "survey_reboot_nodes", side_effect=[running_survey, stopped_survey]), \
             patch.object(spark, "local_boot_id", return_value="laptop-boot"), \
             patch.object(spark, "local_host_aliases", return_value={"macbook"}), \
             patch.object(spark, "stop_memguard", return_value=subprocess.CompletedProcess([], 0, "", "")), \
             patch.object(spark, "memguard_is_active", return_value=False), \
             patch.object(spark, "cool_for_reboot", side_effect=fake_cool), \
             patch.object(spark, "run_ssh", side_effect=fake_ssh), \
             patch.object(spark, "wait_for_rebooted_nodes", side_effect=fake_wait), \
             contextlib.redirect_stdout(io.StringIO()):
            rc = spark.command_cluster_reboot(args_apply)
        self.assertEqual(rc, 0)
        # Containers stopped first, then cool_for_reboot, then worker (dgx2) rebooted before head (dgx1), then wait!
        self.assertEqual(
            events[-4:],
            ["cool_for_reboot", "reboot:dgx2", "reboot:dgx1", "wait_for_rebooted_nodes"],
        )

    def test_candidate_reboot_refuses_foreign_hold_and_cools_before_reboot(self):
        from spark_ds41f import candidate as cand

        parsed = spark.parser().parse_args(["candidate", "reboot", "tp4-ring"])
        self.assertEqual(parsed.testbed, "tp4-ring")
        self.assertEqual(parsed.cool_below, 49.0)
        self.assertEqual(parsed.cool_dwell, 120.0)
        self.assertFalse(parsed.apply)

        testbed = cand.TESTBEDS["tp4-ring"]
        held_state = cand.QueueState(
            testbed=testbed,
            hold={"holder": "someone-else", "heartbeat": "2026-12-09T12:00:00Z"},
            head="deadbeef" * 5,
            pending=[],
            running=[],
            done=[],
            failed=[],
            watchers=[],
            runners=[],
            containers=[],
            runs={},
        )
        with patch.object(cand, "read_state", return_value=held_state), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(cand.Refused, "held by 'someone-else'"):
                cand.command_reboot(parsed, ssh=object())

    def candidate_reboot(self, hold_after=None, container_after=""):
        """`candidate reboot --apply` on cool nodes, the hold or a container changing meanwhile."""
        from spark_ds41f import candidate as cand

        args = spark.parser().parse_args(["candidate", "reboot", "tp4-ring", "--cool-dwell", "30", "--apply"])
        clock, rebooted = [0.0], []

        def call(host, script, **kwargs):
            if "systemctl reboot" in script:
                rebooted.append(host)
                return cand.Result(0, "", "")
            if "docker info" in script:
                return cand.Result(0, f"new-{host}\n", "")
            containers = container_after if clock[0] else ""
            return cand.Result(0, f"boot_id=old-{host}\ncontainers={containers}\n"
                                  "temp_mc=43200\nservice=0\nfloor=0\nfan1=2700\nfan2=4185\n", "")

        def state(ssh, testbed):
            return cand.QueueState(testbed=testbed, hold=hold_after if clock[0] else None, head="d" * 40, pending=[],
                                   running=[], done=[], failed=[], watchers=[], runners=[], containers=[], runs={})

        with patch.object(cand, "read_state", side_effect=state), contextlib.redirect_stdout(io.StringIO()):
            try:
                cand.command_reboot(args, ssh=Mock(call=call), clock=lambda: clock[0],
                                    sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds))
                return None, rebooted
            except cand.Refused as refused:
                return str(refused), rebooted

    def test_candidate_reboot_looks_again_after_cooling(self):
        refusal, rebooted = self.candidate_reboot()
        self.assertIsNone(refusal)
        self.assertEqual(len(rebooted), 4)
        refusal, rebooted = self.candidate_reboot(hold_after={"holder": "someone-else"})
        self.assertIn("the hold changed while the nodes cooled (holder 'someone-else')", refusal)
        self.assertEqual(rebooted, [])
        refusal, rebooted = self.candidate_reboot(container_after="spark-ds41f")
        self.assertIn("spark-ds41f started while the nodes cooled", refusal)
        self.assertEqual(rebooted, [])

    def test_candidate_heartbeat_uses_the_hold_lock_and_leaves_a_closing_window_alone(self):
        from spark_ds41f import candidate as cand

        with tempfile.TemporaryDirectory() as home:
            hold = Path(home) / "spark-hold.json"
            old = {"holder": "me", "heartbeat": "2026-01-01T00:00:00Z"}

            def refresh(holder):
                hold.write_text(json.dumps(old))
                done = subprocess.run(["bash", "-c", cand.refresh_hold_heartbeat_script(holder)],
                                      env={**os.environ, "HOME": home}, capture_output=True, text=True)
                return done.returncode, json.loads(hold.read_text())["heartbeat"] != old["heartbeat"]

            self.assertEqual(refresh("me"), (0, True))
            self.assertEqual(refresh("someone-else"), (0, False))
            self.assertEqual(sorted(os.listdir(home)), ["spark-hold.json", "spark-hold.lock"])
            with open(Path(home) / "spark-hold.lock", "a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertEqual(refresh("me"), (1, False))


if __name__ == "__main__":
    unittest.main()
