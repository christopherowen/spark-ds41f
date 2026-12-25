"""Energy per token: power samples matched to a suite's measured windows."""
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from spark_ds41f import bench, energy, sonar


def sampled(watts: float, every: float, start: float = 0.0, end: float = 400.0) -> list[tuple[float, float]]:
    return [(start + i * every, watts) for i in range(int((end - start) / every) + 1)]


class MeasureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.describe = sonar.module("stats").describe

    def suite(self, *steps: dict, tps: float = 200.0) -> None:
        (self.out / "suite.json").write_text(json.dumps({"steps": list(steps)}))
        (self.out / "c16.json").write_text(json.dumps({"summary": {"output_tps": {"mean": tps, "ci95_pct": 3.0}}}))

    def step(self, exit: int = 0) -> dict:
        return {"id": "c16", "command": "run", "output": "c16.json", "exit": exit}

    def measure(self, windows: list[dict], samples: dict) -> dict:
        return energy.measure(self.out, windows, samples, self.describe)

    def test_only_power_inside_the_window_counts(self) -> None:
        self.suite(self.step())
        warm_up = [(at, 500.0) for at in range(0, 60)]
        nodes = {name: {"gpu": warm_up + sampled(watts, 15, 60, 360)} for name, watts in (("a", 80.0), ("b", 120.0))}
        entry = self.measure([{"step": "c16", "start": 60, "end": 360}], nodes)["c16"]
        self.assertEqual((entry["scope"], entry["watts"], entry["samples"]), ("gpu", 200.0, 21))
        self.assertEqual(entry["node_watts"], {"a": 80.0, "b": 120.0})
        self.assertEqual((entry["tokens"], entry["joules_per_1k_tokens"], entry["ci95_pct"]), ("output", 1000.0, 3.0))

    def test_system_power_is_used_only_when_every_node_has_it(self) -> None:
        self.suite(self.step())
        window = [{"step": "c16", "start": 60, "end": 360}]
        both = {name: {"gpu": sampled(80, 15), "system": sampled(150, 1)} for name in ("a", "b")}
        self.assertEqual((self.measure(window, both)["c16"]["scope"], self.measure(window, both)["c16"]["watts"]),
                         ("system", 300.0))
        del both["b"]["system"]
        self.assertEqual((self.measure(window, both)["c16"]["scope"], self.measure(window, both)["c16"]["watts"]),
                         ("gpu", 160.0))

    def test_prefill_is_pooled_by_size_and_refused_when_too_short(self) -> None:
        self.suite({"id": "prefill", "command": "prefill", "output": "prefill.json", "exit": 0})
        windows = [{"step": "prefill", "start": at, "end": at + 40, "size": 524288, "prompt_tokens": 500000}
                   for at in (0, 100, 200)] + [{"step": "prefill", "start": 300, "end": 302, "size": 32768,
                                                "prompt_tokens": 32000}]
        measured = self.measure(windows, {"a": {"gpu": sampled(100, 15)}})
        # 100 W x 120 s over 1.5M prompt tokens.
        self.assertEqual((measured["prefill 524288"]["tokens"], measured["prefill 524288"]["joules_per_1k_tokens"]),
                         ("prompt", 8.0))
        self.assertIsNone(measured["prefill 32768"]["scope"])
        self.assertNotIn("joules_per_1k_tokens", measured["prefill 32768"])
        self.assertIn("not measured", energy.lines(measured)[1])

    def test_a_failed_step_and_missing_telemetry_give_no_figure(self) -> None:
        window = [{"step": "c16", "start": 60, "end": 360}]
        self.suite(self.step(exit=3))
        self.assertEqual(self.measure(window, {"a": {"gpu": sampled(80, 15)}}), {})
        self.suite(self.step())
        for samples in ({}, {"a": {}}, {"a": {"gpu": sampled(80, 15)}, "b": {}}):
            self.assertIsNone(self.measure(window, samples)["c16"]["scope"])

    def test_the_reference_is_shown_only_for_the_same_scope_and_node_count(self) -> None:
        def entry(joules: float, scope: str = "gpu", nodes: int = 2) -> dict:
            return {"c16": {"tokens": "output", "scope": scope, "samples": 20, "watts": 200.0, "ci95_pct": 2.0,
                            "node_watts": {str(n): 100.0 for n in range(nodes)}, "joules_per_1k_tokens": joules}}

        self.assertIn("reference 1,000.0 (+10.0%)", energy.lines(entry(1100.0), entry(1000.0))[0])
        for other in (None, {}, entry(1000.0, scope="system"), entry(1000.0, nodes=3)):
            self.assertNotIn("reference", energy.lines(entry(1100.0), other)[0])


class WindowsTest(unittest.TestCase):
    def test_the_suite_notes_its_load_and_prefill_windows_in_wall_time(self) -> None:
        load, prefill, suite = (sonar.module(name) for name in ("load", "prefill", "suite"))
        with tempfile.TemporaryDirectory() as tmp:
            noted = Path(tmp) / "windows.jsonl"
            noted.touch()
            now = time.monotonic()

            def main(argv: list[str]) -> int:
                if argv[0] == "prefill":
                    prefill.run("http://127.0.0.1:9", "m", [32768], repeats=2, vllm=False)
                else:
                    load.run("http://127.0.0.1:9", "m", [], load.Load(mode="closed", concurrency=0, warmup_s=0.0,
                                                                      duration_s=0.2, batches=2), metrics={},
                             log=lambda message: None)
                return 0

            steps = [{"id": "c16", "command": "run", "args": {}}, {"id": "prefill", "command": "prefill", "args": {}}]
            reply = {"sent": now, "first": now + 2, "prompt_tokens": 32000, "error": None}
            with mock.patch.dict(os.environ, {sonar.WINDOWS_ENV: str(noted)}), \
                    mock.patch.object(load.prom, "scrape", return_value={}), \
                    mock.patch.object(prefill, "document", return_value=("text", 32000)), \
                    mock.patch.object(prefill.client, "stream_chat", return_value=reply):
                os.environ.pop("SPARK_BENCH_COOL", None)
                suite.run(main, "http://127.0.0.1:9", {"name": "mini", "steps": steps}, tmp, log=lambda message: None)
            windows = energy.read_windows(noted)
        self.assertEqual([(w["step"], w.get("size")) for w in windows], [("c16", None), ("prefill", 32768), ("prefill", 32768)])
        self.assertAlmostEqual(windows[0]["end"] - windows[0]["start"], 0.2, places=3)
        self.assertAlmostEqual(windows[1]["end"] - windows[1]["start"], 2.0, places=3)
        self.assertTrue(all(abs(w["start"] - time.time()) < 60 for w in windows))

    def test_nothing_is_noted_outside_a_bench(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop(sonar.WINDOWS_ENV, None)
            sonar.note_window("c16", 0.0, 1.0)


class WatchTest(unittest.TestCase):
    def test_power_lines_become_timestamped_samples(self) -> None:
        watch = bench.MemoryWatch.__new__(bench.MemoryWatch)
        watch.lock, watch.halt, watch.strict_thermal, watch.floor_kib = threading.Lock(), self.fail, False, 0
        watch.state, watch.thermal, watch.power = {"a": {"last": None}}, {"a": {}}, {"a": {}}
        watch._read("a", mock.Mock(stdout=["P 151250000\n", "P \n", "M 9000000 0\n", "T 62,25,2405,99,0,0,100,0,64900\n",
                                           "T [N/A],25,2405,[N/A],0,0,100,0,64900\n"]))
        samples = watch.power_samples()["a"]
        self.assertEqual({scope: [watts for _, watts in taken] for scope, taken in samples.items()},
                         {"system": [151.25], "gpu": [99.0]})
        self.assertLess(abs(samples["gpu"][0][0] - time.time()), 5)

    def test_the_node_script_reads_the_driver_by_name_and_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for index, (name, labels) in enumerate((("nvme", ["sys_total"]), ("dgx_spbm_power", ["gpu", "sys_total"]))):
                device = Path(tmp) / f"hwmon{index}"
                device.mkdir()
                (device / "name").write_text(name + "\n")
                for number, label in enumerate(labels, 1):
                    (device / f"power{number}_label").write_text(label + "\n")
                    (device / f"power{number}_input").write_text(f"{index}{number}000000\n")
            for root, expected in ((tmp, ["P 12000000"]), (tmp + "/none", [])):
                script = bench.MemoryWatch.SCRIPT.replace("/sys/class/hwmon", root).replace("sleep 1", "exit")
                printed = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.splitlines()
                self.assertEqual([line for line in printed if line.startswith("P")], expected)


if __name__ == "__main__":
    unittest.main()
