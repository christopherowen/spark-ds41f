"""host/recovery/spark-management-health with stand-in system commands."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

RECOVERY = Path(__file__).resolve().parents[1] / "host" / "recovery"


class ManagementHealthTest(unittest.TestCase):
    def test_ssh_is_restarted_even_when_the_log_cannot_be_written(self) -> None:
        for logger in (0, 1):
            with self.subTest(logger=logger), tempfile.TemporaryDirectory() as directory:
                actions = Path(directory) / "actions"
                for name, body in (
                    ("systemctl", f'case "$1" in is-active) exit 3;; is-enabled) exit 1;; esac; echo "$*" >>{actions}'),
                    ("ss", "true"), ("logger", f"exit {logger}"),
                ):
                    command = Path(directory) / name
                    command.write_text(f"#!/bin/sh\n{body}\n")
                    command.chmod(0o755)
                subprocess.run([str(RECOVERY / "spark-management-health")], timeout=10,
                               env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}"})
                self.assertEqual(actions.read_text(), "restart ssh.service\n")

    def test_a_stuck_check_ends(self) -> None:
        unit = (RECOVERY / "spark-management-health.service").read_text()
        self.assertIn("TimeoutStartSec=45s", unit)


if __name__ == "__main__":
    unittest.main()
