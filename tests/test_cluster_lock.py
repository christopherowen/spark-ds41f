"""One operation at a time changes a node: the lock's real script, over a local stand-in for ssh."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import spark_ds41f as spark

NODES = {"ssh_user": "u", "nodes": [{"name": "dgx1", "head": True, "rank": 0}, {"name": "dgx2", "head": False, "rank": 1}]}
# Each node is a directory; dgx9 is a node that is down.
SSH = """#!/bin/bash
for target; do command=$target; done
host=${@: -2:1}; host=${host#u@}
[ "$host" = dgx9 ] && { echo "No route to host" >&2; exit 255; }
mkdir -p "$NODE_HOMES/$host"
HOME="$NODE_HOMES/$host" exec /bin/bash -c "$command"
"""
FLOCK = f"""#!{sys.executable}
import fcntl, sys
try:
    fcntl.flock(int(sys.argv[-1]), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(1)
"""


class ClusterLockTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tools = Path(folder.name) / "bin"
        tools.mkdir()
        for name, text in (("ssh", SSH), ("flock", FLOCK)):
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        environment = mock.patch.dict(os.environ, {"PATH": f"{tools}:{os.environ['PATH']}", "NODE_HOMES": folder.name})
        environment.start()
        self.addCleanup(environment.stop)

    def lock(self, operation: str = "cluster start of a.json", nodes: dict = NODES):
        return spark.ClusterLock(nodes, operation)

    def test_a_second_operation_is_told_who_holds_the_nodes(self) -> None:
        with self.lock() as first:
            self.assertEqual(first.problems, [])
            with self.lock("cluster sync of b.json") as second:
                self.assertEqual(len(second.problems), 2)
                for problem in second.problems:
                    self.assertRegex(problem, r"^dgx[12]: in use: cluster start of a\.json by .+ \(pid \d+\), since \d{4}-")
        with self.lock() as third:
            self.assertEqual(third.problems, [])

    def test_profiles_on_other_nodes_do_not_wait(self) -> None:
        with self.lock(nodes={**NODES, "nodes": NODES["nodes"][:1]}), \
                self.lock(nodes={**NODES, "nodes": NODES["nodes"][1:]}) as other:
            self.assertEqual(other.problems, [])

    def test_a_refused_operation_lets_go_of_the_nodes_it_got(self) -> None:
        with self.lock(nodes={**NODES, "nodes": NODES["nodes"][1:]}):
            with self.lock() as refused:
                self.assertEqual(len(refused.problems), 1)
            with self.lock(nodes={**NODES, "nodes": NODES["nodes"][:1]}) as free:
                self.assertEqual(free.problems, [])

    def test_a_holder_that_dies_or_sleeps_frees_the_nodes(self) -> None:
        def killed(lock):
            for process in lock.held.values():
                process.kill()

        for name, lease, end in (("killed", 120, killed), ("asleep", 1, lambda lock: None)):
            with self.subTest(name), mock.patch.object(spark, "LOCK_LEASE_SECONDS", lease), \
                    mock.patch.object(spark.ClusterLock, "keep", lambda lock: None), self.lock() as holder:
                end(holder)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    with self.lock() as next_one:
                        if not next_one.problems:
                            break
                    time.sleep(0.1)
                self.assertEqual(next_one.problems, [])

    def test_the_lock_outlives_its_lease_while_the_holder_works(self) -> None:
        with mock.patch.object(spark, "LOCK_LEASE_SECONDS", 1), self.lock():
            time.sleep(2.5)
            with self.lock("another") as second:
                self.assertEqual(len(second.problems), 2)

    def test_the_connections_survive_the_terminals_signals(self) -> None:
        with self.lock() as lock:
            for process in lock.held.values():
                self.assertNotEqual(os.getsid(process.pid), os.getsid(0))

    def run_command(self, command, action: str, nodes: dict = NODES) -> tuple[int, int, str]:
        args = argparse.Namespace(apply=True, cluster_config="config/cluster.json")
        out = io.StringIO()
        with mock.patch.object(spark, "configuration", return_value=({}, nodes, {})), \
                mock.patch.object(spark, action, return_value=0) as act, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = command(args)
        return code, act.call_count, out.getvalue()

    def test_start_sync_and_reboot_refuse_and_stop_goes_ahead(self) -> None:
        commands = ((spark.command_cluster_start, "start_cluster"), (spark.command_cluster_sync, "sync_cluster"),
                    (spark.command_cluster_reboot, "reboot_cluster"))
        for command, action in commands:
            self.assertEqual(self.run_command(command, action), (0, 1, ""))
        with self.lock():
            for command, action in commands:
                code, acted, out = self.run_command(command, action)
                self.assertEqual((code, acted), (1, 0), action)
                self.assertIn("ERROR: dgx1: in use: cluster start of a.json", out)
            code, acted, out = self.run_command(spark.command_cluster_stop, "stop_cluster")
            self.assertEqual((code, acted), (0, 1))
            self.assertIn("in use: cluster start of a.json", out)
            self.assertIn("stopping anyway", out)

    def test_a_node_that_is_down_is_an_error_not_a_free_lock(self) -> None:
        down = {**NODES, "nodes": [*NODES["nodes"], {"name": "dgx9", "head": False, "rank": 2}]}
        code, acted, out = self.run_command(spark.command_cluster_start, "start_cluster", down)
        self.assertEqual((code, acted), (1, 0))
        self.assertIn("ERROR: dgx9: cannot take the cluster lock: No route to host", out)


if __name__ == "__main__":
    unittest.main()
