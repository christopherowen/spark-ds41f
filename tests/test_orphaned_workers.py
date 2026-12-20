"""Operator cleanup of a failed serving group, with no Docker or SSH access."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_ds41f as spark
from spark_ds41f import lab, model_watch, orphan_watch


class GroupFixture(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for key in ("HOLD", "LEGACY_HOLD", "HOLD_LOCK", "REQUEST", "LEGACY_REQUEST"):
            stack.enter_context(mock.patch.object(lab, key, tmp / key))
        self.profile = spark.DEFAULT_CLUSTER_CONFIG
        self.config = spark.read_cluster(self.profile, shape="tp4-ring")
        self.nodes = spark.read_json("config/examples/nodes-ring4.json")
        stack.enter_context(mock.patch.object(spark, "configuration", return_value=(self.config, self.nodes, {})))
        self.head = spark.head_node(self.nodes)
        stack.enter_context(mock.patch.object(spark.socket, "gethostname", return_value=self.head["name"]))
        self.local_boot = stack.enter_context(mock.patch.object(spark, "local_boot_id", return_value="local-boot"))
        self.api = stack.enter_context(mock.patch.object(model_watch, "failure", return_value="offline"))
        self.connect = stack.enter_context(mock.patch.object(socket, "create_connection",
                                                            side_effect=ConnectionRefusedError))
        self.remote_boot = "local-boot"
        self.items = {}
        self.actions = []
        self.blocked = set()
        self.failed = set()
        self.stuck = set()
        self.missing = set()
        self.out = io.StringIO()
        stack.enter_context(contextlib.redirect_stdout(self.out))
        stack.enter_context(contextlib.redirect_stderr(self.out))
        stack.enter_context(mock.patch.object(spark, "run_ssh", side_effect=self.ssh))
        for node in self.nodes["nodes"]:
            rank = node["rank"]
            self.items[rank] = {
                "Id": str(rank + 1) * 64,
                "Image": "sha256:" + "a" * 64,
                "HostConfig": {"RestartPolicy": {"Name": "no"}},
                "State": dict(Status="running" if rank else "exited", Running=bool(rank),
                              ExitCode=0 if rank else 137, StartedAt="start", FinishedAt="end", OOMKilled=False),
                "Config": dict(Image=self.config["container"]["image"],
                               Cmd=spark.expected_command(self.config, node),
                               Labels={"spark.cluster-config": self.profile, "spark.launch-id": "b" * 32}),
            }

    def ssh(self, nodes, node, *argv, timeout):
        self.assertGreater(timeout, 0)
        rank = node["rank"]
        item = self.items[rank]

        def result(code=0, output=""):
            return subprocess.CompletedProcess(argv, code, output, "")

        if argv[:2] == ("sh", "-c"):
            self.assertIn("spark-hold.json", argv[2])
            return result(int(rank in self.blocked))
        if argv == ("cat", "/proc/sys/kernel/random/boot_id"):
            return result(output=self.remote_boot)
        if argv == ("id", "-u"):
            return result(output=str(os.getuid()))
        if argv[:2] == ("docker", "inspect"):
            if rank in self.missing:
                return result(1)
            return result(output=json.dumps([item]))
        if argv[:2] == ("docker", "stop"):
            self.assertTrue(lab.HOLD.exists())
            self.assertEqual(argv[-1], item["Id"])
            self.assertNotEqual(rank, 0)
            self.actions.append(rank)
            if rank in self.failed:
                return result(1)
            if rank not in self.stuck:
                item["State"].update(Status="exited", Running=False)
            return result()
        self.fail(f"unexpected operation {argv}")

    def cleanup(self, *flags):
        args = spark.parser().parse_args(["--cluster-config", self.profile, "cluster", "stop",
                                          "--orphaned", *flags])
        return args.func(args)


class OrphanedWorkersTest(GroupFixture):
    def test_tp4_plan_then_stop_only_live_peers_by_id(self):
        self.items[2]["State"].update(Status="exited", Running=False)
        self.assertEqual(self.cleanup(), 0)
        self.assertIn("exit=137", self.out.getvalue())
        self.assertIn("shape:   unchanged", self.out.getvalue())
        self.assertEqual(self.actions, [])
        self.assertFalse(lab.HOLD.exists())
        self.assertEqual(self.cleanup("--apply"), 0)
        self.assertCountEqual(self.actions, [1, 3])
        self.assertFalse(lab.HOLD.exists())
        self.assertEqual(self.cleanup("--apply"), 0)
        self.assertCountEqual(self.actions, [1, 3])

    def refused(self):
        self.assertEqual(self.cleanup("--apply"), 1)
        self.assertEqual(self.actions, [])

    def test_require_failed_head_and_offline_service(self):
        for fields in (dict(ExitCode=0), dict(ExitCode=None), dict(ExitCode=True),
                       dict(Running=True, Status="running"), dict(Status="restarting")):
            with self.subTest(fields=fields), mock.patch.dict(self.items[0]["State"], fields):
                self.refused()
        self.connect.side_effect = None
        self.refused()
        self.assertFalse(lab.HOLD.exists())

    def test_refuse_before_any_stop_if_any_rank_is_unknown(self):
        for rank in (0, 3):
            with self.subTest(rank=rank):
                self.missing = {rank}
                self.refused()
        self.missing.clear()
        worker = self.items[3]
        spec = worker["Config"]
        for target, changes in (
            (worker, dict(Id="bad")), (worker, dict(Image="sha256:" + "d" * 64)),
            (spec, dict(Image="another-image")), (spec, dict(Cmd=["private"])),
            (spec, dict(Cmd=spec["Cmd"][:-1])), (spec, dict(Labels={})),
            (spec["Labels"], {"spark.cluster-config": "different"}),
            (spec["Labels"], {"spark.launch-id": "c" * 32}),
            (worker["State"], dict(Status="paused")), (worker["HostConfig"]["RestartPolicy"], dict(Name="always")),
        ):
            with self.subTest(changes=changes), mock.patch.dict(target, changes):
                self.refused()
        self.assertNotIn("private", self.out.getvalue())
        self.assertFalse(lab.HOLD.exists())

    def test_head_only_and_reservations(self):
        with mock.patch.object(self.local_boot, "return_value", "different-boot"):
            self.refused()
        for path in (lab.HOLD, lab.LEGACY_HOLD, lab.REQUEST, lab.LEGACY_REQUEST):
            path.write_text("{}")
            self.refused()
            self.assertEqual(path.read_text(), "{}")
            path.unlink()
        self.blocked.add(2)
        self.refused()
        self.assertFalse(lab.HOLD.exists())

    def test_ssh_alias_identifies_this_head_by_boot_id(self):
        with mock.patch.object(spark.socket, "gethostname", return_value="site-hostname"):
            self.assertEqual(self.cleanup(), 0)
        self.remote_boot = ""
        self.refused()

    def test_changed_group_during_preflight(self):
        for rank, field in ((0, "Id"), (3, "Id"), (1, "StartedAt")):
            target = self.items[rank] if field == "Id" else self.items[rank]["State"]
            with self.subTest(rank=rank), mock.patch.dict(target):
                def replace(*args, **kwargs):
                    target[field] = "e" * 64
                    raise ConnectionRefusedError

                self.connect.side_effect = replace
                self.refused()
        self.assertFalse(lab.HOLD.exists())

    def test_stop_failure_retains_hold_and_attempts_other_workers(self):
        self.failed.add(2)
        self.assertEqual(self.cleanup("--parallel", "--apply"), 1)
        self.assertCountEqual(self.actions, [1, 2, 3])
        self.assertTrue(lab.HOLD.exists())
        self.assertTrue(self.items[2]["State"]["Running"])
        self.assertIn("stop failed", self.out.getvalue())

    def test_verify_exit_even_after_successful_docker_stop(self):
        self.stuck.add(1)
        self.assertEqual(self.cleanup("--apply"), 1)
        self.assertTrue(lab.HOLD.exists())
        self.assertIn("still running", self.out.getvalue())

    def test_no_stop_if_launch_changes_after_taking_hold(self):
        write = lab.write_json_atomic

        def changed(path, data):
            write(path, data)
            self.items[0]["Id"] = "e" * 64

        with mock.patch.object(lab, "write_json_atomic", side_effect=changed):
            self.refused()
        self.assertTrue(lab.HOLD.exists())

    def test_pending_request_after_taking_hold_blocks_stops(self):
        write = lab.write_json_atomic

        def requested(path, data):
            write(path, data)
            lab.REQUEST.write_text("pending")

        with mock.patch.object(lab, "write_json_atomic", side_effect=requested):
            self.refused()
        self.assertTrue(lab.HOLD.exists())
        self.assertEqual(lab.REQUEST.read_text(), "pending")

    def test_refuse_partial_map_and_malformed_hold(self):
        with mock.patch.dict(self.nodes, nodes=self.nodes["nodes"][:3]):
            self.refused()
        lab.HOLD.write_text("null")
        self.refused()
        self.assertEqual(lab.HOLD.read_text(), "null")

    def test_cannot_remove_or_apply_without_profile(self):
        with self.assertRaises(SystemExit):
            self.cleanup("--remove", "--apply")
        with self.assertRaisesRegex(SystemExit, "--cluster-config"):
            spark.command_cluster_stop(argparse.Namespace(apply=True, cluster_config=None, orphaned=True))
        self.assertEqual(self.actions, [])


class WatchTest(GroupFixture):
    def setUp(self):
        super().setUp()
        self.items[0]["State"].update(Status="running", Running=True, ExitCode=0)
        self.api.return_value = None
        self.guard = "a" * 32
        self.head_id = self.items[0]["Id"]
        self.environment = "MEMGUARD_PHASE=steady INTERVAL=2"
        self.message = (f"unexpected exit of {self.config['container']['name']} during steady serving "
                        f"(container exit=137) oom=false finished=end image_id={self.items[0]['Image']}")
        self.journal = self.message
        self.journal_calls = 0
        self.journal_delay = 0
        self.on_exit = lambda: None
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(orphan_watch, "local", side_effect=self.local))
        stack.enter_context(mock.patch.object(orphan_watch.time, "sleep"))
        self.wait = stack.enter_context(mock.patch.object(orphan_watch, "wait_for_exit", side_effect=self.exit))

    def local(self, *cmd):
        if cmd[0] == "docker":
            return self.head_id
        if cmd[:2] == ("systemctl", "show"):
            self.assertIn("--property=InvocationID", cmd)
            self.assertIn("--property=ActiveState", cmd)
            self.assertIn("--property=Environment", cmd)
            return (f"InvocationID={self.guard}\nActiveState=active\n"
                    f"Environment={self.environment}")
        self.assertEqual(cmd[0], "journalctl")
        self.assertIn("_SYSTEMD_INVOCATION_ID=" + self.guard, cmd)
        self.journal_calls += 1
        if self.journal_calls <= self.journal_delay:
            return ""
        return self.journal

    def exit(self, cid, health):
        self.assertEqual(cid, self.head_id)
        self.assertFalse(lab.HOLD.exists())
        self.assertFalse(lab.HOLD_LOCK.exists())
        self.items[0]["State"].update(Status="exited", Running=False, ExitCode=137)
        self.api.return_value = "offline"
        self.on_exit()
        return 137

    def watch(self, *flags):
        args = spark.parser().parse_args(["--cluster-config", self.profile, "cluster", "stop",
                                          "--watch-orphans", *flags])
        return args.func(args)

    def test_plan_then_one_confirmed_exit(self):
        self.assertEqual(self.watch(), 0)
        self.wait.assert_not_called()
        self.assertFalse(lab.HOLD_LOCK.exists())
        self.assertEqual(self.watch("--apply"), 0)
        self.wait.assert_called_once()
        self.assertCountEqual(self.actions, [1, 2, 3])
        self.assertFalse(lab.HOLD.exists())

    def test_clean_exit_leaves_workers_alone(self):
        self.wait.side_effect = None
        self.wait.return_value = 0
        self.assertEqual(self.watch("--apply"), 0)
        self.assertEqual(self.actions, [])

    def test_unhealthy_start_or_invalid_guard(self):
        self.api.return_value = "timeout"
        self.assertEqual(self.watch("--apply"), 1)
        self.api.return_value = None
        for guard in ("", "0" * 32):
            with self.subTest(guard=guard):
                self.guard = guard
                self.assertEqual(self.watch("--apply"), 1)
        self.guard = "a" * 32
        for environment in ("MEMGUARD_PHASE=startup INTERVAL=0.25",
                            "MEMGUARD_PHASE=steady", "MEMGUARD_PHASE=steady INTERVAL=0",
                            "MEMGUARD_PHASE=steady INTERVAL=bad"):
            with self.subTest(environment=environment):
                self.environment = environment
                self.assertEqual(self.watch("--apply"), 1)
        self.wait.assert_not_called()
        self.assertEqual(self.actions, [])

    def test_guard_polling_interval_is_part_of_confirmation_deadline(self):
        self.environment = "MEMGUARD_PHASE=steady INTERVAL=30"
        self.journal_delay = 24
        self.assertEqual(self.watch("--apply"), 0)
        self.assertEqual(self.journal_calls, 25)
        self.assertCountEqual(self.actions, [1, 2, 3])
        self.assertFalse(lab.HOLD.exists())

    def test_refuse_coordinated_stop_and_stale_journal(self):
        for message in ("", self.message.replace("finished=end", "finished=previous"),
                        self.message.replace("exit=137", "exit=1"), self.message.replace("false", "true")):
            with self.subTest(message=message):
                self.items[0]["State"].update(Status="running", Running=True, ExitCode=0)
                self.api.return_value = None
                self.journal = message
                self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])
        self.assertFalse(lab.HOLD.exists())

    def test_refuse_replacement_or_restart_during_wait(self):
        for target, field in ((self.items[0], "Id"), (self.items[1], "Id"),
                              (self.items[2]["State"], "StartedAt")):
            with self.subTest(field=field), mock.patch.dict(target):
                self.items[0]["State"].update(Status="running", Running=True, ExitCode=0)
                self.api.return_value = None
                self.on_exit = lambda: target.update({field: "f" * 64})
                self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])

    def test_new_hold_while_waiting(self):
        self.on_exit = lambda: lab.HOLD.write_text("{}")
        self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])
        self.assertEqual(lab.HOLD.read_text(), "{}")

    def test_unknown_port_state_cannot_authorize_shutdown(self):
        self.connect.side_effect = TimeoutError
        self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])

    def test_unreachable_worker_after_exit(self):
        self.on_exit = lambda: self.missing.add(3)
        self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])

    def test_watch_cancellation(self):
        self.wait.side_effect = KeyboardInterrupt
        self.assertEqual(self.watch("--apply"), 0)
        self.assertFalse(lab.HOLD.exists())
        self.assertEqual(self.actions, [])

    def test_reachable_http_port_despite_failed_model_probe(self):
        self.connect.side_effect = None
        self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])

    def test_port_reoccupied_after_initial_exit_confirmation(self):
        self.connect.side_effect = [ConnectionRefusedError, mock.MagicMock()]
        self.on_exit = lambda: setattr(self.api, "return_value", "HTTP 503")
        self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])
        self.assertFalse(lab.HOLD.exists())

    def test_port_reoccupied_after_taking_hold_blocks_each_stop(self):
        def connect(*args, **kwargs):
            if lab.HOLD.exists():
                return mock.MagicMock()
            raise ConnectionRefusedError

        self.connect.side_effect = connect
        self.assertEqual(self.watch("--apply"), 1)
        self.assertEqual(self.actions, [])
        self.assertTrue(lab.HOLD.exists())


class WaitTests(GroupFixture):
    def child(self, responses, code=0):
        process = mock.MagicMock()
        child = process.return_value.__enter__.return_value
        child.communicate.side_effect = responses
        child.returncode = code
        child.poll.return_value = code
        return process

    def test_outage_warns_then_recovers_without_triggering_cleanup(self):
        timeout = subprocess.TimeoutExpired(["docker", "wait"], 10)
        process = self.child([timeout, timeout, timeout, ("0\n", None)])
        health = mock.Mock(side_effect=[["rank 2"], ["rank 2"], []])
        with mock.patch.object(subprocess, "Popen", process):
            self.assertEqual(orphan_watch.wait_for_exit("selected", health), 0)
        self.assertEqual(process.call_args.args[0], ["docker", "wait", "selected"])
        self.assertEqual(self.out.getvalue().count("cannot confirm rank 2"), 1)
        self.assertIn("rank 2 responding again", self.out.getvalue())
        self.assertEqual(self.actions, [])

    def test_wait_errors_cannot_become_exit_codes(self):
        for reply, status in (("", 0), ("137\n0", 0), ("137", 1)):
            with self.subTest(reply=reply), mock.patch.object(
                subprocess, "Popen", self.child([(reply, None)], status)
            ), self.assertRaises(RuntimeError):
                orphan_watch.wait_for_exit("selected", lambda: [])

    def test_five_second_ssh_timeout_is_only_a_warning(self):
        self.items[0]["State"].update(Status="running", Running=True, ExitCode=0)
        self.api.return_value = None
        armed = spark.orphan_workers.survey(self.config, self.nodes, self.profile, arming=True)

        def probe(nodes, node, *cmd, timeout):
            self.assertEqual(timeout, 5)
            if node["rank"] == 2:
                raise subprocess.TimeoutExpired("ssh", timeout)
            rank = armed[node["rank"]]
            return subprocess.CompletedProcess(cmd, 0, f"{rank.container_id} true {rank.started}\n", "")

        with mock.patch.object(spark, "run_ssh", side_effect=probe):
            self.assertEqual(list(orphan_watch.unavailable(self.config, self.nodes, armed)), ["rank 2"])
        self.assertEqual(self.actions, [])


if __name__ == "__main__":
    unittest.main()
