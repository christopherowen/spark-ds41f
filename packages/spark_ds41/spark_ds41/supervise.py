"""Watches the processes of a started server in place of the process that started them.

`vllm serve` starts the Rust API server and the engine and then only waits for them, with all of vLLM and torch imported: about 1 GiB on the head for nothing, as much as the Python API server takes that the Rust one replaces.
Once both are up, `take_over` replaces that process with this file (`exec`): the process id, the children and the CPUs stay, the memory goes. This file imports the standard library only and holds about 10 MiB.

It does what `wait_for_completion_or_failure` and the clean-up behind it do. SIGTERM and SIGINT stop the API server and then the engine, which has `shutdown_timeout` for its requests; the exit code is 0. When either ends by itself the other is stopped and the exit code is that of a failure,
except after a clean exit. What does not end in its time is killed with everything it started.
"""
import json
import os
import signal
import sys
import time

WAKE = (signal.SIGCHLD, signal.SIGTERM, signal.SIGINT)


def take_over(server: int, engines: dict[int, str], shutdown_timeout: float, cleanup: float, unlink: list[str]) -> None:
    """Replace this process. `cleanup` is what the engine gets to end when no request is waited for. Returns only if the replacement fails."""
    spec = {"server": server, "engines": engines, "shutdown_timeout": shutdown_timeout, "cleanup": cleanup, "unlink": unlink}
    sys.stdout.flush()
    sys.stderr.flush()
    # A signal between here and the other side waits there.
    before = signal.pthread_sigmask(signal.SIG_BLOCK, WAKE)
    try:
        os.execv(sys.executable, [sys.executable, "-I", "-S", os.path.abspath(__file__), json.dumps(spec)])
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def say(text: str) -> None:
    print(f"(Supervisor pid={os.getpid()}) {text}", flush=True)


def descendants(pid: int) -> list[int]:
    found = []
    try:
        for thread in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{thread}/children") as f:
                for child in map(int, f.read().split()):
                    found += [child, *descendants(child)]
    except OSError:  # it is gone
        pass
    return found


class Supervisor:
    def __init__(self, spec: dict):
        self.names = {spec["server"]: "API server", **{int(pid): name for pid, name in spec["engines"].items()}}
        self.server, self.engines = spec["server"], [int(pid) for pid in spec["engines"]]
        self.shutdown_timeout, self.cleanup, self.unlink = spec["shutdown_timeout"], spec["cleanup"], spec["unlink"]
        self.ended: dict[int, int | None] = {}

    def reap(self) -> None:
        for pid in self.names:
            if pid not in self.ended:
                try:
                    done, status = os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:  # it ended before the take-over and its code is lost
                    self.ended[pid] = None
                else:
                    if done:
                        self.ended[pid] = os.waitstatus_to_exitcode(status)

    def stop(self, pids: list[int], timeout: float) -> None:
        for pid in pids:
            if pid not in self.ended:
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while any(pid not in self.ended for pid in pids) and (left := deadline - time.monotonic()) > 0:
            signal.sigtimedwait(WAKE, min(left, 1.0))
            self.reap()
        for pid in pids:
            if pid not in self.ended:
                say(f"{self.names[pid]} (pid {pid}) did not end in {timeout:.0f} s, killing it")
                for each in [*descendants(pid), pid]:
                    try:
                        os.kill(each, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                os.waitpid(pid, 0)
                self.ended[pid] = -signal.SIGKILL

    def run(self) -> int:
        asked = False
        self.reap()
        while not self.ended and not asked:
            info = signal.sigwaitinfo(WAKE)
            asked = info.si_signo != signal.SIGCHLD
            self.reap()
        failed = [pid for pid, code in self.ended.items() if code != 0]
        if asked:
            say(f"stopping; requests have up to {self.shutdown_timeout:.0f} s")
        else:
            for pid, code in self.ended.items():
                say(f"{self.names[pid]} (pid {pid}) ended with exit code {'unknown' if code is None else code}, stopping the others")
        deadline = time.monotonic() + self.shutdown_timeout
        self.stop([self.server], max(self.shutdown_timeout if asked else 0.0, 5.0))
        waits = asked and self.shutdown_timeout > 0
        self.stop(self.engines, max(deadline - time.monotonic(), 0.0) if waits else self.cleanup)
        for path in self.unlink:
            try:
                os.unlink(path)
            except OSError:
                pass
        # multiprocessing's resource tracker removes shared memory once the engine is gone.
        end = time.monotonic() + 2
        while time.monotonic() < end:
            try:
                if os.waitpid(-1, os.WNOHANG)[0] == 0:
                    time.sleep(0.02)
            except ChildProcessError:
                break
        return 1 if failed and not asked else 0


def main() -> None:
    signal.pthread_sigmask(signal.SIG_BLOCK, WAKE)
    sys.exit(Supervisor(json.loads(sys.argv[1])).run())


if __name__ == "__main__":
    main()
