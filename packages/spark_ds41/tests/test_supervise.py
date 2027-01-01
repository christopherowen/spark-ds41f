"""The process that watches the server after the start, with small processes in place of the server and the engine. Needs Linux, no vLLM."""
import os
import pathlib
import signal
import subprocess
import sys
import textwrap
import time

import pytest

FILE = pathlib.Path(__file__).parents[1] / "spark_ds41" / "supervise.py"
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")

# Starts both, prints their ids, lets one of them be reaped early if asked, and hands over as `vllm serve` does.
PARENT = """
import importlib.util, subprocess, sys, threading, time
spec = importlib.util.spec_from_file_location("supervise", {file!r}); supervise = importlib.util.module_from_spec(spec); spec.loader.exec_module(supervise)
ballast = b"x" * (200 << 20)
server = subprocess.Popen([sys.executable, "-c", {server!r}]); engine = subprocess.Popen([sys.executable, "-c", {engine!r}])
threading.Thread(target=server.wait, daemon=True).start()
print(server.pid, engine.pid, flush=True); time.sleep({pause})
supervise.take_over(server.pid, {{engine.pid: "EngineCore"}}, {timeout}, {cleanup}, [{socket!r}])
"""
WAITS = "import signal, time; print('up', flush=True); time.sleep(60)"
STUBBORN = "import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('child', subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']).pid, flush=True); time.sleep(60)"
DRAINS = "import signal, sys, time; signal.signal(signal.SIGTERM, lambda *a: (time.sleep(1), print('drained', flush=True), sys.exit(0))); print('up', flush=True); time.sleep(60)"


def start(tmp_path, server=WAITS, engine=WAITS, pause=0.3, timeout=0, cleanup=2.0):
    socket = tmp_path / "socket"
    socket.touch()
    code = textwrap.dedent(PARENT).format(file=str(FILE), server=server, engine=engine, pause=pause, timeout=timeout, cleanup=cleanup, socket=str(socket))
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    ids = []
    while len(ids) < 2:  # the children may write first
        words = parent.stdout.readline().split()
        ids = [int(w) for w in words] if words and all(w.isdigit() for w in words) else []
    return parent, *ids


def watching(parent):
    for _ in range(200):
        if b"supervise.py" in pathlib.Path(f"/proc/{parent.pid}/cmdline").read_bytes() and b"-S" in pathlib.Path(f"/proc/{parent.pid}/cmdline").read_bytes():
            time.sleep(0.2)
            return
        time.sleep(0.02)
    raise AssertionError("no take-over")


def gone(pid):
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def test_keeps_the_process_and_gives_the_memory_back(tmp_path):
    parent, server, engine = start(tmp_path)
    watching(parent)
    held = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in pathlib.Path(f"/proc/{parent.pid}/smaps_rollup").read_text().splitlines()[1:])}
    assert held["Anonymous"] < 20 << 10  # KiB; the process before it held 200 MiB more
    assert not gone(server) and not gone(engine)
    parent.send_signal(signal.SIGTERM)
    assert parent.wait(10) == 0
    assert gone(server) and gone(engine) and not (tmp_path / "socket").exists()


@pytest.mark.parametrize("which", [1, 2])
@pytest.mark.parametrize("sign", [signal.SIGKILL, signal.SIGTERM])
def test_ends_when_either_dies(tmp_path, which, sign):
    processes = start(tmp_path)
    watching(processes[0])
    os.kill(processes[which], sign)
    assert processes[0].wait(10) == 1
    assert gone(processes[1]) and gone(processes[2])


def test_a_server_that_ended_before_the_take_over(tmp_path):
    parent, _, engine = start(tmp_path, server="raise SystemExit(3)", pause=0.5)
    assert parent.wait(10) == 1
    assert gone(engine)


def test_a_signal_during_the_take_over_is_not_lost(tmp_path):
    for delay in (0.28, 0.3, 0.32, 0.34, 0.36):
        parent, server, engine = start(tmp_path)
        time.sleep(delay)
        parent.send_signal(signal.SIGTERM)
        code = parent.wait(10)
        # Before the take-over this test's parent has no handler and just dies, as `vllm serve` does not.
        if code != -signal.SIGTERM:
            assert code == 0 and gone(server) and gone(engine)
        else:
            os.kill(server, signal.SIGKILL), os.kill(engine, signal.SIGKILL)


def test_requests_may_finish(tmp_path):
    parent, _, engine = start(tmp_path, engine=DRAINS, timeout=10)
    watching(parent)
    parent.send_signal(signal.SIGINT)
    out = parent.stdout.read()
    assert parent.wait(10) == 0 and "drained" in out and "killing" not in out


def test_kills_what_does_not_end(tmp_path):
    parent, _, engine = start(tmp_path, engine=STUBBORN, cleanup=1.0)
    watching(parent)
    started = time.monotonic()
    parent.send_signal(signal.SIGTERM)
    out = parent.stdout.read()
    assert parent.wait(10) == 0 and time.monotonic() - started < 5
    child = next(int(line.split()[1]) for line in out.splitlines() if line.startswith("child")) if "child" in out else None
    assert gone(engine) and "killing it" in out and (child is None or gone(child))
