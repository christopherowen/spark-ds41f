"""scripts/step_cost.py: a step's cost per kernel family, from a trace or from its archived summary.

The archived summaries this file reads are the six under experiments/2026-12-01-profile/receipts/analysis
that the token-diversity report regenerates its tables from. The directory's other receipts (the text
tables, the kinds and single-load summaries) and the window's own analyser scripts are on fork
aotsukiqx/upstream-pkg-tilelang @ b9f0aa349, with the wider test that reads them.
"""

import contextlib
import importlib.util
import io
import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


step_cost = load("step_cost", ROOT / "scripts" / "step_cost.py")
ANALYSIS = ROOT / "experiments" / "2026-12-01-profile" / "receipts" / "analysis"
REPORT = ROOT / "experiments" / "2026-12-02-token-diversity-cost" / "README.md"
# The two traces this repository keeps (rank 0, the 2026-09 r5 stack on three nodes).
TRACES = tuple(sorted(next((ROOT / "experiments" / name / "runs" / run).glob("*.pt.trace.json.gz"))
                      for name, run in (("2026-09-24-kk-speed-tuning", "profile-c1"),
                                        ("2026-09-24-improvement-leads", "profile-engramtp-c1"))))


def run(*argv: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        if step_cost.main(list(argv)):
            raise AssertionError(f"rc != 0 for {argv}")
    return out.getvalue()


def summary(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text(encoding="utf-8"))


def fmt_none_field(width: int) -> str:
    """fmt(None, width): the dash field a None cell prints, by fmt's own rule."""
    return " " * (width - 1) + "-"


def kernel_event(ts: float, dur: float, name: str, stream: int = 1) -> dict:
    """An X kernel event, the only shape extract() needs."""
    return {"ph": "X", "cat": "kernel", "ts": ts, "dur": dur, "name": name, "args": {"stream": stream}}


STEPLESS_DIAGNOSTIC = "steps: none found (no step annotation, no --steps, no step kernel): per-step numbers need --steps"


def stepless_report() -> dict:
    """A report whose steps['count'] is None: analyze() builds one whenever the trace has no
    step annotation, no --steps and no once-a-step kernel (render_single's guard at L545
    answers this report with the diagnostic)."""
    return {
        "trace": "synthetic-rank0.json",
        "meta": {"vllm_version": "test", "host_name": "test"},
        "categories": {"kernel": 1},
        "annotation_names": {},
        "window": {"first_ts": 0.0, "window_us": 1000.0, "launches": 1, "streams": 1},
        "decode_only": False,
        "steps": {"count": None, "source": "none"},
        "per_step": {"window_ms": None, "busy_ms": None, "idle_ms": None, "launches": None},
        "idle_share": 0.0,
        "families": {},
        "kernels": [],
        "gaps": [],
        "memcpy": {"count": 0, "sum_ms": None},
    }


class ArchivedSummaries(unittest.TestCase):
    """The summaries the report reads, one from another where the report derives it."""

    def test_a_diff_regenerates_from_its_two_sides(self):
        text = run("--summary", str(ANALYSIS / "c16-k1-steady.json"), str(ANALYSIS / "c16-k16-steady.json"),
                   "--label", "c16-k1=c16-k16", "--top", "25")
        self.assertEqual(text, run("--summary", str(ANALYSIS / "diff-c16-k1-vs-k16-steady16.json"), "--top", "25"))


class TheProfileReadmeNumbers(unittest.TestCase):
    """The profile's tables 1 to 4 (its README is on the fork), from the summaries they name."""

    @classmethod
    def setUpClass(cls):
        cls.k1 = summary("c16-k1-steady.json")
        cls.k16 = summary("c16-k16-steady.json")
        cls.span = summary("c16-k1-lockstep-A-by-span.json")

    def test_table_1_the_grouped_gemm_is_the_whole_difference(self):
        diff = step_cost.diff_reports(self.k1, self.k16, 25, "c16-k1", "c16-k16")
        gemm = next(row for row in diff["families"] if row["family"] == "MoE grouped GEMM")
        self.assertEqual((round(gemm["a_owned"], 3), round(gemm["b_owned"], 3), round(gemm["b_owned"] - gemm["a_owned"], 3)),
                         (54.689, 101.096, 46.407))
        self.assertEqual(round(diff["check"]["window_ms"], 3), 45.590)
        # The books close: the kernel deltas and the idle delta are the window delta.
        self.assertAlmostEqual(diff["check"]["kernels_ms"] + diff["check"]["idle_ms"], diff["check"]["window_ms"], places=6)
        # One kernel: no other moves by more than 0.35 ms a step.
        kernel = next(row for row in diff["kernels"] if row["name"] == "moe_grouped_fp8_fp4_gemm_kernel")
        self.assertEqual((round(kernel["a_owned"], 3), round(kernel["b_owned"], 3)), (54.689, 101.096))
        others = [abs(row["b_owned"] - row["a_owned"]) for row in diff["kernels"] + diff["rest"]
                  if row["name"] != "moe_grouped_fp8_fp4_gemm_kernel"]
        self.assertLessEqual(max(others), 0.35)
        # Every other family is within 0.6 ms; the GPU is idle for no step time.
        families = [abs(row["b_owned"] - row["a_owned"]) for row in diff["families"] if row["family"] != "MoE grouped GEMM"]
        self.assertLess(max(families), 0.6)
        self.assertLess(abs(self.k1["per_step"]["idle_ms"]), 0.1)
        self.assertLess(abs(self.k16["per_step"]["idle_ms"]), 0.1)
        # At the same launch count.
        self.assertAlmostEqual(gemm["a_launches"], gemm["b_launches"], delta=0.2)

    def test_table_2_lockstep_to_drift(self):
        lockstep, middle, drift = self.span["buckets"]
        self.assertEqual([row["steps"] for row in self.span["buckets"]], [201, 188, 296])
        for row, length, gemm in ((lockstep, 47.3, 18.43), (middle, 63.1, 30.99), (drift, 81.4, 45.38)):
            self.assertEqual(round(row["mean_span_ms"], 1), length)
            self.assertEqual(round(row["owned_ms"]["MoE grouped GEMM"], 2), gemm)
        delta = self.span["delta_last_minus_first"]
        self.assertEqual(round(delta["families"]["MoE grouped GEMM"], 2), 26.95)
        self.assertAlmostEqual(delta["kernels_ms"], delta["span_ms"], places=2)

    def test_markdown_diff_is_the_readme_table(self):
        text = run("--summary", str(ANALYSIS / "diff-c16-k1-vs-k16-steady16.json"), "--markdown", "--top", "10")
        self.assertIn("| +46.407 | 54.689 | 101.096 | +0.1 | 55.362 | 101.467 | MoE grouped GEMM |", text)
        self.assertIn("| window +45.590 | 84.932 | 130.522 | +4.2 launches | | | idle -0.074 / +0.018 |", text)
        self.assertIn("Σ kernel Δ +45.50 + idle Δ +0.09 = +45.59 against the window Δ +45.59 ms per step.", text)

    def test_markdown_span_is_the_readme_table(self):
        text = run("--summary", str(ANALYSIS / "c16-k1-lockstep-A-by-span.json"), "--markdown")
        self.assertIn("| 201 (< 55 ms) | 47.27 |", text)
        self.assertIn("18.43 |", text)
        self.assertIn("| 296 (>= 70 ms) | 81.41 |", text)
        self.assertIn("45.38 |", text)


class TheReportReadmeTables(unittest.TestCase):
    """experiments/2026-12-02-token-diversity-cost/README.md: section 2's commands print its tables,
    and section 1.3 is its summaries."""

    NAMED = ("collectives", "dense GEMM", "mhc", "L2 prefetch")

    @classmethod
    def setUpClass(cls):
        cls.readme = REPORT.read_text(encoding="utf-8")
        cls.prose = " ".join(cls.readme.split())
        cls.span = summary("c16-k1-lockstep-A-by-span.json")
        cls.k16 = summary("c16-k16-steady.json")

    def test_the_commands_print_the_tables(self):
        commands = re.findall(r"^(python3 scripts/step_cost\.py --summary \$A/\S+ .*)$", self.readme, re.M)
        tables = [table.rstrip("\n") for table in re.findall(r"```markdown\n(.*?)```", self.readme, re.S)]
        self.assertEqual(len(commands), 4)
        self.assertEqual(len(tables), 4)
        printed = [run(*shlex.split(command.replace("$A/", f"{ANALYSIS}/"))[2:]).rstrip("\n") for command in commands]
        # Each of the four commands prints one of the README's four tables byte for byte, in order.
        self.assertEqual(printed, tables)

    def test_the_step_table(self):
        lockstep, middle, drift = self.span["buckets"]
        self.assertEqual([row["steps"] for row in self.span["buckets"]], [201, 188, 296])
        self.assertEqual(self.k16["steps"]["decode"], 79)
        # Steps of intermediate length (188 of 63.12 ms) read 30.99 ms.
        self.assertEqual((round(middle["mean_span_ms"], 2), round(middle["owned_ms"]["MoE grouped GEMM"], 2)), (63.12, 30.99))
        # Step ms, the grouped GEMM and the four named families; launches; the rest's ceiling: the table's three rows.
        rows = ((lockstep["mean_span_ms"], lockstep["owned_ms"], lockstep["launches"],
                 (47.27, 18.43, 10.92, 6.39, 2.41, 3.64), 1517, 2.7),
                (drift["mean_span_ms"], drift["owned_ms"], drift["launches"],
                 (81.41, 45.38, 13.96, 7.83, 3.64, 4.17), 1512, 2.8),
                (self.k16["per_step"]["window_ms"], {name: row["owned_ms"] for name, row in self.k16["families"].items()},
                 self.k16["per_step"]["launches"], (130.52, 101.10, 12.24, 5.53, 2.67, 4.17), 1517, 2.7))
        for step_ms, owned, launches, expected, launches_expected, rest in rows:
            with self.subTest(expected=expected):
                self.assertEqual(tuple(round(ms, 2) for ms in
                                       (step_ms, owned["MoE grouped GEMM"], *(owned[name] for name in self.NAMED))), expected)
                self.assertEqual(round(launches), launches_expected)
                self.assertLessEqual(max(ms for name, ms in owned.items()
                                          if name != "MoE grouped GEMM" and name not in self.NAMED), rest)
        # The answer, over the same three rows: the collectives move 3.05 ms (10.92 to 13.96 ms a
        # step) and every other family at most 2.30 ms (the dense GEMM, 5.53 to 7.83).
        tables = [row[1] for row in rows]
        low, high = min(table["collectives"] for table in tables), max(table["collectives"] for table in tables)
        self.assertEqual((round(low, 2), round(high, 2), round(high - low, 2)), (10.92, 13.96, 3.05))
        moved = {name: max(table[name] for table in tables) - min(table[name] for table in tables)
                 for name in tables[0] if name not in ("MoE grouped GEMM", "collectives")}
        self.assertEqual((max(moved, key=moved.get), round(max(moved.values()), 2)), ("dense GEMM", 2.30))
        dense = (min(table["dense GEMM"] for table in tables), max(table["dense GEMM"] for table in tables))
        self.assertIn(f"({low:.2f} to {high:.2f} ms a step)", self.prose)
        self.assertIn(f"at most 2.30 ms (the dense GEMM, {dense[0]:.2f} to {dense[1]:.2f})", self.prose)

    def test_the_step_table_cells_come_from_the_summary(self):
        # The step table's cells are the summary's numbers: the steps read, the step ms, the grouped
        # GEMM and the launches of each of its three rows. Only the prose had assertions before;
        # these cells had none, so a stale table cell would pass the suite.
        lines = self.readme.split("\n")
        head = next(index for index, line in enumerate(lines) if line.startswith("| Load (16 streams"))
        rows = [[cell.strip() for cell in row.split("|")[1:-1]] for row in lines[head:head + 5]]
        # Header, delimiter and the three data rows are one 6-column table: the old delimiter row
        # carried 7 cells and broke the table.
        self.assertEqual({len(row) for row in rows}, {6})
        cells = rows[2:]
        lockstep, _middle, drift = self.span["buckets"]
        k16 = self.k16
        rows = ((cells[0], lockstep["steps"], lockstep["mean_span_ms"], lockstep["owned_ms"]["MoE grouped GEMM"], lockstep["launches"]),
                (cells[1], drift["steps"], drift["mean_span_ms"], drift["owned_ms"]["MoE grouped GEMM"], drift["launches"]),
                (cells[2], k16["steps"]["count"], k16["per_step"]["window_ms"],
                 k16["families"]["MoE grouped GEMM"]["owned_ms"], k16["per_step"]["launches"]))
        for row, steps, span_ms, gemm, launches in rows:
            with self.subTest(load=row[0]):
                self.assertEqual(row[1], f"{steps}")
                self.assertEqual(row[2], f"{round(span_ms, 2):.2f}")
                self.assertEqual(row[3], f"**{round(gemm, 2):.2f}**")
                self.assertEqual(row[5], f"{round(launches):,}")
        # Section 2: drafter + verification is 0.50 / 0.64 / 0.78 over the three buckets.
        pairs = [(bucket["owned_ms"]["speculative verification"], bucket["owned_ms"]["drafter (dspark)"])
                 for bucket in self.span["buckets"]]
        self.assertEqual([tuple(round(ms, 2) for ms in (verification + drafter, verification, drafter))
                          for verification, drafter in pairs], [(0.50, 0.28, 0.22), (0.64, 0.38, 0.26), (0.78, 0.48, 0.30)])
        self.assertIn("(" + " / ".join(f"{verification + drafter:.2f}" for verification, drafter in pairs) + " here: "
                      + ", ".join(f"{verification:.2f} + {drafter:.2f}" for verification, drafter in pairs) + ")", self.prose)

    def test_the_step_growth_sentence(self):
        a, b = summary("c16-k1-steady.json"), summary("c16-k16-steady.json")
        diff = step_cost.diff_reports(a, b, 25, "c16-k1", "c16-k16")
        gemm = next(row for row in diff["kernels"] if row["name"] == "moe_grouped_fp8_fp4_gemm_kernel")
        # The step grows by 45.59 ms and the grouped GEMM by 46.41 ms.
        self.assertEqual((round(diff["check"]["window_ms"], 2), round(gemm["b_owned"] - gemm["a_owned"], 2)), (45.59, 46.41))
        # 0.64 to 1.18 ms a launch at 85.9 to 86.0 launches a step.
        self.assertEqual((round(gemm["a_owned"] / gemm["a_launches"], 2), round(gemm["b_owned"] / gemm["b_launches"], 2),
                          round(gemm["a_launches"], 1), round(gemm["b_launches"], 1)), (0.64, 1.18, 85.9, 86.0))
        # No other kernel moves by more than 0.35 ms, the idle moves by 0.09 ms, and the two are the window.
        self.assertLessEqual(max(abs(row["b_owned"] - row["a_owned"]) for row in diff["kernels"] + diff["rest"]
                                 if row["name"] != "moe_grouped_fp8_fp4_gemm_kernel"), 0.35)
        self.assertEqual(round(diff["check"]["idle_ms"], 2), 0.09)
        self.assertEqual(round(diff["check"]["kernels_ms"] + diff["check"]["idle_ms"], 2), round(diff["check"]["window_ms"], 2))
        # The README names the two windows the 45.59 ms is read between: each load's sixteen-stream
        # decode steps as a whole (165 and 79), not the by-span table's drift bucket, 296 steps of
        # another trace of the one-prompt load (81.41 ms, which would read 49.11).
        drift = summary("c16-k1-lockstep-A-by-span.json")["buckets"][2]
        self.assertEqual((a["steps"]["count"], b["steps"]["count"]), (165, 79))
        self.assertEqual((round(a["per_step"]["window_ms"], 2), round(b["per_step"]["window_ms"], 2)), (84.93, 130.52))
        self.assertEqual((drift["steps"], round(drift["mean_span_ms"], 2), round(b["per_step"]["window_ms"] - drift["mean_span_ms"], 2)),
                         (296, 81.41, 49.11))
        self.assertIn(f"the first table's `c16-k1` ({a['steps']['count']} steps, {a['per_step']['window_ms']:.2f} ms)", self.prose)
        self.assertIn(f"`c16-k16` ({b['steps']['count']} steps, {b['per_step']['window_ms']:.2f} ms)", self.prose)

    def test_the_context_pair(self):
        pair = summary("diff-c8-ctx0-vs-ctx32K-steady8.json")
        # The steady 8-stream decode step costs 87.90 ms at no context and 88.48 ms at 32K per stream
        # (87.895 and 88.484 in the summary).
        self.assertEqual((round(pair["a"]["per_step"]["window_ms"], 3), round(pair["b"]["per_step"]["window_ms"], 3)), (87.895, 88.484))
        # Attention +0.28, collectives +0.88, grouped GEMM -1.43.
        rows = {row["family"]: row for row in pair["diff"]["families"]}
        self.assertEqual(tuple(round(rows[name]["b_owned"] - rows[name]["a_owned"], 2)
                               for name in ("attention", "collectives", "MoE grouped GEMM")), (0.28, 0.88, -1.43))


class TraceMode(unittest.TestCase):
    """The trace mode on the two traces this repository keeps: a trace's text is its summary's text,
    and --grids splits a kernel by its launch grid."""

    def test_the_text_of_a_trace_is_the_text_of_its_summary(self):
        first, second = TRACES
        text = run("--trace", str(first), str(second), "--label", "kk=engramtp", "--decode-only", "--top", "25")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diff.json"
            with contextlib.redirect_stdout(io.StringIO()):
                step_cost.main(["--trace", str(first), str(second), "--label", "kk=engramtp", "--decode-only", "--top", "25",
                                "--json", str(path)])
            self.assertEqual(run("--summary", str(path), "--top", "25"), text)

    def test_grids_split_a_kernel_by_its_launch_grid(self):
        first = TRACES[0]
        with tempfile.TemporaryDirectory() as directory:
            plain, split = Path(directory) / "plain.json", Path(directory) / "split.json"
            with contextlib.redirect_stdout(io.StringIO()):
                step_cost.main(["--trace", str(first), "--json", str(plain)])
                step_cost.main(["--trace", str(first), "--grids", "--json", str(split)])
            plain, split = json.loads(plain.read_text(encoding="utf-8")), json.loads(split.read_text(encoding="utf-8"))
        self.assertTrue(any("[" in row["name"] and "x" in row["name"] for row in split["kernels"]))
        self.assertEqual(sum(row["launches"] for row in plain["kernels"]), sum(row["launches"] for row in split["kernels"]))
        self.assertAlmostEqual(plain["per_step"]["busy_ms"], split["per_step"]["busy_ms"], places=9)
        for family, row in plain["families"].items():
            self.assertAlmostEqual(row["owned_ms"], split["families"][family]["owned_ms"], places=9)
            self.assertEqual(row["launches"], split["families"][family]["launches"])


class TheSweepArithmetic(unittest.TestCase):
    """The union arithmetic on synthetic traces: the window's last end, a period's busy that must
    not go negative, the stepless report's diagnostic, alone as families (not kernels), and the
    step-kernel fallback under --grids."""

    @staticmethod
    def kernel(ts: float, dur: float, name: str, stream: int = 1, grid: list | None = None) -> dict:
        event = {"ph": "X", "cat": "kernel", "ts": ts, "dur": dur, "name": name, "args": {"stream": stream}}
        if grid:
            event["args"]["grid"] = grid
        return event

    @staticmethod
    def annotation(ts: float, dur: float, name: str) -> dict:
        return {"ph": "X", "cat": "user_annotation", "ts": ts, "dur": dur, "name": name}

    def trace(self, directory: str, events: list[dict]) -> str:
        path = Path(directory) / "synthetic.json"
        path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
        return str(path)

    def test_the_window_ends_at_the_last_end_not_the_last_start(self):
        # A kernel that starts last and ends first: the window is the first start to the last END
        # (the last kernel in (start, stop) order can end earlier than one started before it).
        families = step_cost.load_families(ROOT / "scripts" / "kernel-families.json")
        with tempfile.TemporaryDirectory() as directory:
            path = self.trace(directory, [self.kernel(0.0, 1000.0, "gemm_long_kernel"),
                                          self.kernel(500.0, 200.0, "gemm_late_kernel")])
            report = step_cost.analyze(path, families)
        self.assertEqual(report["window"]["window_us"], 1000.0)

    def test_a_kernel_straddling_the_period_end_never_makes_busy_negative(self):
        # One period [0, 1000] us, two overlapping dense GEMMs in it, the second ending past it:
        # the first contributes 1000 - 100 = 900 us, and the second must clip its contribution to
        # the period (the old code charged the part of the period the first already ran past back
        # off busy, and busy went negative).
        families = step_cost.load_families(ROOT / "scripts" / "kernel-families.json")
        with tempfile.TemporaryDirectory() as directory:
            path = self.trace(directory, [self.annotation(0.0, 1000.0, "execute_context_0(0)_generation_16(96)"),
                                          self.kernel(100.0, 1900.0, "gemm_a_kernel"),
                                          self.kernel(200.0, 2800.0, "gemm_b_kernel")])
            out = step_cost.kinds(path, 16)
        self.assertEqual(out["kinds"][0]["kind"], "decode, full 16 streams")
        self.assertEqual(round(out["kinds"][0]["busy_ms"], 3), 0.9)

    def test_a_stepless_report_prints_its_diagnostic_line(self):
        # steps["count"] is None: the window line must not multiply per-step ms by None before the
        # diagnostic; the diagnostic line is the whole report after it.
        families = step_cost.load_families(ROOT / "scripts" / "kernel-families.json")
        with tempfile.TemporaryDirectory() as directory:
            path = self.trace(directory, [self.kernel(0.0, 1000.0, "gemm_long_kernel")])
            report = step_cost.analyze(path, families)
        self.assertIsNone(report["steps"]["count"])
        text = step_cost.render_single(report, 0)
        self.assertIn("steps: none found", text)

    def test_alone_is_the_time_of_no_other_family_not_of_one_kernel(self):
        # Two dense GEMMs overlapping for 500 us: alone counts the families running, so the whole
        # overlap is dense-GEMM-alone time (a kernel count read 0 there). Owned is beside the point
        # of the fix and must not move: 1000 + 500.
        families = step_cost.load_families(ROOT / "scripts" / "kernel-families.json")
        kernels = sorted([(0.0, 1000.0, "gemm_a_kernel", 1), (500.0, 1500.0, "gemm_b_kernel", 1)])
        result = step_cost.sweep(kernels, families)
        self.assertEqual(round(result["owned_family"]["dense GEMM"], 3), 1500.0)
        self.assertEqual(round(result["alone_family"]["dense GEMM"], 3), 1500.0)

    def test_the_step_kernel_fallback_reads_bare_names_under_grids(self):
        # --grids suffixes every kernel name with its grid; the fallback (no annotations, no
        # --steps) must still find the once-a-step kernel by its bare name.
        events = [self.kernel(100.0 * index, 20.0, "gemm_kernel", grid=[2, 1, 1]) for index in range(10)]
        events += [self.kernel(50.0 + 100.0 * index, 30.0, "mhc_post_collapse_kernel", grid=[8, 1, 1]) for index in range(3)]
        extracted = step_cost.extract({"traceEvents": events}, split_grids=True)
        self.assertTrue(any(name.endswith("[2x1x1]") for _start, _end, name, _stream in extracted["kernels"]))
        count, source, detail = step_cost.step_count(extracted, None, False)
        self.assertEqual(source, "step kernel mhc_post_collapse_kernel")
        self.assertEqual(count, 3)
        self.assertEqual(detail["mhc_post_collapse_kernel launches"], 3)
        # With step annotations the fallback is not reached at all (the annotations win first),
        # suffixed names or not.
        annotated = {"traceEvents": events + [self.annotation(0.0, 1000.0, "execute_context_0(0)_generation_16(96)")]}
        count, source, _detail = step_cost.step_count(step_cost.extract(annotated, split_grids=True), None, False)
        self.assertEqual((count, source), (1, "step annotations"))


class TheRoundRecordSentences(unittest.TestCase):
    """The w12 round record's summary sentences must match its own tables: the window
    percentages are computed from the record file (not hand-typed), so a sentence that
    contradicts the tables -- the round's F12.4 -- fails here."""

    def test_the_record_summary_sentences_match_its_tables(self):
        record = (ROOT / "experiments" / "2026-12-02-token-diversity-cost" / "2026-12-24-w12-coderabbit-fixes.md").read_text(encoding="utf-8")
        # Table A (the anchored gate): "case span window% ..." fenced block.
        gate_body = re.search(r"```\ncase\s+span\s+window%.*?\n(.*?)```", record, re.S).group(1)
        rows = [m.groups() for line in gate_body.strip().split("\n")
                if (m := re.match(r"^(\S+)\s+(\S+)\s+([0-9.]+)", line))]
        gate_window = {f"{name} {span}": float(window) for name, span, window in rows}
        # Table B's steady rows carry the same columns as ranges: "0.20–0.98".
        table_b_highs = [float(high) for _name, _low, high in re.findall(r"^(\S+)\s+r3/r2/r1/r0\s+window ([0-9.]+)–([0-9.]+)", record, re.M)]
        gate_max = max(gate_window.items(), key=lambda item: item[1])
        gate_second = sorted(gate_window.items(), key=lambda item: -item[1])[1]
        overall_max = max([gate_max[1]] + table_b_highs)
        # Derived expectations (from the tables just parsed, not from the sentences):
        self.assertEqual((gate_max[0], f"{gate_max[1]:.4f}"), ("c8-ctx0 steady", "0.3773"))
        self.assertEqual((gate_second[0], f"{gate_second[1]:.4f}"), ("c16-k1 steady", "0.3242"))
        self.assertEqual(f"{overall_max:.2f}", "0.98")
        # The sentences: the gate summary names the true max and second, the table-B summary
        # states its own >0.5% window rows and the F3 coupling, and the stale "all <= 0.33%"
        # claim is gone from the file.
        self.assertIn(f"window 最大 {gate_max[1]}% = c8-ctx0 steady，次 {gate_second[1]}%", record)
        self.assertIn("window 列也有 >0.5% 的行（c16-k16 steady 0.20–0.98%", record)
        self.assertNotIn("0.33%", record)


class TheIdleGapFilter(unittest.TestCase):
    """render_single's idle-gap filter at --min-ms: idle_ms is per-step ms already (per(), L306),
    so the comparison is against min_ms in ms, and a summary without a step count carries None."""

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ANALYSIS / "c16-k16-steady.json").read_text(encoding="utf-8"))
        # --count 0: the kernel table off, so a kernel name is in the text only via the gap table.
        cls.text = run("--summary", str(ANALYSIS / "c16-k16-steady.json"), "--count", "0")

    def test_rows_below_the_threshold_are_hidden_and_above_it_listed(self):
        # 65 gap rows, 59 of them under 0.05 ms per step: only gemm_mxfp8_kernel's 0.108 ms lists,
        # and --count 0 keeps the kernel table from being the section that answers.
        self.assertEqual(len(self.report["gaps"]), 65)
        self.assertEqual(sum(1 for row in self.report["gaps"] if row["idle_ms"] >= 0.05), 1)
        self.assertIn("idle gaps of at least 0.05 ms", self.text)
        # The row's mean us: 1000 * idle_ms(0.108 ms/step) * steps(79) / count(8 gaps in the
        # window) = 1069.4 a gap; the 13.5 the table showed before read the per-step ms alone.
        mean_us = 1000 * self.report["gaps"][0]["idle_ms"] * self.report["steps"]["count"] / self.report["gaps"][0]["count"]
        self.assertEqual(round(mean_us, 1), 1069.4)
        self.assertIn(f"{self.report['gaps'][0]['idle_ms']:9.3f}      0.101  {mean_us:8.1f}  [dense GEMM] gemm_mxfp8_kernel", self.text)
        self.assertNotIn("moe_grouped_fp8_fp4_gemm_kernel", self.text)
        self.assertNotIn("(none)", self.text)

    def test_rows_hidden_at_a_threshold_between_two_rows(self):
        # 0.108 ms (gemm_mxfp8_kernel) lists, 0.031 ms (the grouped GEMM) hides.
        text = run("--summary", str(ANALYSIS / "c16-k16-steady.json"), "--min-ms", "0.05", "--count", "0")
        self.assertIn("gemm_mxfp8_kernel", text)
        self.assertNotIn("moe_grouped_fp8_fp4_gemm_kernel", text)
        self.assertNotIn("(none)", text)

    def test_a_none_idle_ms_row_survives_the_filter(self):
        # A gap row's idle_ms is None whenever per() had no step count (L306: None if not
        # step_total), and the threshold compares a per-step ms against min_ms: it can only
        # order KNOWN values, so a None row is kept (the way the sort at L339 already keeps
        # its None). Only the rows are nulled here: a fully stepless report stops at the
        # steps line before the row loop, so the row-level case is exercised on the real
        # render_single with the rows' idle_ms None.
        # Expected table: top=0 means the kernel table lists nothing, but the gap table lists
        # every kept gap row; with all idle_ms None every row is kept, so len(gaps) lines and
        # no "(none)". Each row prints the dash of fmt(None) in its idle ms column.
        report = dict(self.report, gaps=[dict(row, idle_ms=None) for row in self.report["gaps"]])
        text = step_cost.render_single(report, 0)
        kernel = self.report["gaps"][0]["before"][:90]
        self.assertIn("idle gaps of at least 0.05 ms", text)
        self.assertIn(kernel, text)
        self.assertNotIn("  (none)", text)
        # The row line is two spaces + idle ms(9) + two spaces + gaps/step(9) + two spaces +
        # mean us(8) + two spaces + [family] kernel: the idle ms cell is [2:11]. A kept None
        # row prints fmt(None)'s dash field there, never a number.
        row_lines = [line for line in text.split("\n") if kernel in line]
        self.assertEqual(len(row_lines), 1)
        self.assertEqual(row_lines[0][2:11], fmt_none_field(9))

    def test_a_known_idle_ms_row_and_the_mean_us_column(self):
        # The mean-us cell of a gap row is the per-gap average: idle_ms is PER STEP ms
        # (L337 per(total), L306), count is the whole-window gap count (L336), so
        # 1000 * idle_ms * steps / count. On this summary: idle_ms 2.743859, count 20,
        # steps 20 -> 2743.859 us; without the steps factor the same inputs read 137.2.
        text = run("--summary", str(ANALYSIS / "c16-k16-steady.json"), "--count", "0")
        row = self.report["gaps"][0]
        mean_us = 1000 * row["idle_ms"] * self.report["steps"]["count"] / row["count"]
        # This summary: idle_ms 0.1083 ms per step, 8 gaps in the window, 79 steps ->
        # 1000 * 0.1083 * 79 / 8 = 1069.4 us a gap (without the steps factor: 13.5).
        self.assertEqual((row["before"][:90], round(row["idle_ms"], 4), row["count"], self.report["steps"]["count"]),
                         (self.report["gaps"][0]["before"][:90], 0.1083, 8, 79))
        self.assertEqual(round(mean_us, 1), 1069.4)
        # The mean cell is width 8, one decimal: 1069.4 right-aligned in 8 (the row's third
        # field, [24:32] by the same layout as above).
        self.assertIn(f"{mean_us:8.1f}", text)
        # Guarded cells: count 0 divides nothing (steps*idle*1000/0) and a None idle
        # multiplies nothing — both mean cells are fmt(None)'s dash, the rows themselves
        # stay. steps is 79 here, so None steps is the other test's row-level case.
        neutered = dict(self.report, gaps=[dict(row, count=0),
                                            dict(row, idle_ms=None)])
        kernel = row["before"][:90]
        rows = [line for line in step_cost.render_single(neutered, 0).split("\n") if kernel in line]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][2:11], step_cost.fmt(row["idle_ms"], 9))
        self.assertEqual(rows[0][24:32], fmt_none_field(8))
        self.assertEqual(rows[1][2:11], fmt_none_field(9))
        self.assertEqual(rows[1][24:32], fmt_none_field(8))
        # The acceptance trace (2026-09-24 kk-speed-tuning profile-c1 rank0, steps 20): its
        # first gap row is idle_ms 2.743859 ms over 20 gaps -> 1000 * 2.743859 * 20 / 20 =
        # 2743.9 us a gap (without the steps factor: 137.2, twenty times less). TRACES[0]
        # would name the other run (improvement-leads sorts first), so the trace is named.
        first = next((ROOT / "experiments" / "2026-09-24-kk-speed-tuning" / "runs" / "profile-c1").glob("*.pt.trace.json.gz"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kk.json"
            with contextlib.redirect_stdout(io.StringIO()):
                step_cost.main(["--trace", str(first), "--json", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((report["steps"]["count"], report["gaps"][0]["idle_ms"], report["gaps"][0]["count"]),
                         (20, 2.743859130859375, 20))
        text = run("--trace", str(first), "--count", "0")
        self.assertIn("  2743.9  ", text)


class TheInspectWindow(unittest.TestCase):
    """inspect's window line is the first kernel's start to the LAST kernel END: kernels are
    sorted by (start, end), so a kernel that starts last and ends first must not truncate it."""

    def test_the_window_ends_at_the_last_end_not_the_last_start(self):
        # Fixture: one kernel [0, 1000], one that starts later and ends earlier [500, 700].
        # Expected window = max(end) - min(start) = 1000 us = 1.0 ms; the old form
        # (kernels[-1][1] - kernels[0][0]) reads 700 - 0 = 0.7 ms because the last STARTED
        # kernel ends first.
        events = [kernel_event(0.0, 1000.0, "gemm_long_kernel"),
                  kernel_event(500.0, 200.0, "gemm_short_kernel")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inspect.json"
            path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            text = step_cost.inspect(str(path), step_cost.load_families(ROOT / "scripts" / "kernel-families.json"))
        self.assertIn("1.0 ms window", text)
        self.assertNotIn("0.7 ms window", text)


class TheMarkdownSteplessGuards(unittest.TestCase):
    """The markdown renderers must answer a stepless report with the same diagnostic as
    render_single's, before formatting any normalized metric (per-step ms is None there)."""

    def test_markdown_single_says_steps_are_missing(self):
        # markdown_single's first line formats steps['count'] with :g: on the stepless
        # report that raises TypeError before anything prints; the expected behaviour is the
        # diagnostic (the L545 sentence) and nothing else.
        text = step_cost.markdown_single(stepless_report())
        self.assertIn(STEPLESS_DIAGNOSTIC, text)

    def test_markdown_diff_names_the_side_without_steps(self):
        # markdown_diff formats both sides' counts; with A stepless and B known the expected
        # answer is the diagnostic naming A (and with both stepless, naming both).
        a, b = stepless_report(), stepless_report()
        b["steps"]["count"] = 79
        b["per_step"] = {"window_ms": 130.5, "busy_ms": 130.0, "idle_ms": 0.5, "launches": 1517.0}
        text = step_cost.markdown_diff(a, b, "A", "B", 10)
        self.assertIn(STEPLESS_DIAGNOSTIC, text)
        self.assertIn("A", text)


class TheIdleGapFilter(unittest.TestCase):
    """render_single's idle-gap filter at --min-ms: idle_ms is per-step ms already (per(), L306),
    so the comparison is against min_ms in ms, and a summary without a step count carries None."""

    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ANALYSIS / "c16-k16-steady.json").read_text(encoding="utf-8"))
        # --count 0: the kernel table off, so a kernel name is in the text only via the gap table.
        cls.text = run("--summary", str(ANALYSIS / "c16-k16-steady.json"), "--count", "0")

    def test_rows_below_the_threshold_are_hidden_and_above_it_listed(self):
        # 65 gap rows, 59 of them under 0.05 ms per step: only gemm_mxfp8_kernel's 0.108 ms lists,
        # and --count 0 keeps the kernel table from being the section that answers.
        self.assertEqual(len(self.report["gaps"]), 65)
        self.assertEqual(sum(1 for row in self.report["gaps"] if row["idle_ms"] >= 0.05), 1)
        self.assertIn("idle gaps of at least 0.05 ms", self.text)
        # The row's mean us: 1000 * idle_ms(0.108 ms/step) * steps(79) / count(8 gaps in the
        # window) = 1069.4 a gap; the 13.5 the table showed before read the per-step ms alone.
        mean_us = 1000 * self.report["gaps"][0]["idle_ms"] * self.report["steps"]["count"] / self.report["gaps"][0]["count"]
        self.assertEqual(round(mean_us, 1), 1069.4)
        self.assertIn(f"{self.report['gaps'][0]['idle_ms']:9.3f}      0.101  {mean_us:8.1f}  [dense GEMM] gemm_mxfp8_kernel", self.text)
        self.assertNotIn("moe_grouped_fp8_fp4_gemm_kernel", self.text)
        self.assertNotIn("(none)", self.text)

    def test_rows_hidden_at_a_threshold_between_two_rows(self):
        # 0.108 ms (gemm_mxfp8_kernel) lists, 0.031 ms (the grouped GEMM) hides.
        text = run("--summary", str(ANALYSIS / "c16-k16-steady.json"), "--min-ms", "0.05", "--count", "0")
        self.assertIn("gemm_mxfp8_kernel", text)
        self.assertNotIn("moe_grouped_fp8_fp4_gemm_kernel", text)
        self.assertNotIn("(none)", text)

    def test_a_none_idle_ms_row_survives_the_filter(self):
        # A gap row's idle_ms is None whenever per() had no step count (L306: None if not
        # step_total), and the threshold compares a per-step ms against min_ms: it can only
        # order KNOWN values, so a None row is kept (the way the sort at L339 already keeps
        # its None). Only the rows are nulled here: a fully stepless report stops at the
        # steps line before the row loop, so the row-level case is exercised on the real
        # render_single with the rows' idle_ms None.
        # Expected table: top=0 means the kernel table lists nothing, but the gap table lists
        # every kept gap row; with all idle_ms None every row is kept, so len(gaps) lines and
        # no "(none)". Each row prints the dash of fmt(None) in its idle ms column.
        report = dict(self.report, gaps=[dict(row, idle_ms=None) for row in self.report["gaps"]])
        text = step_cost.render_single(report, 0)
        kernel = self.report["gaps"][0]["before"][:90]
        self.assertIn("idle gaps of at least 0.05 ms", text)
        self.assertIn(kernel, text)
        self.assertNotIn("  (none)", text)
        # The row line is two spaces + idle ms(9) + two spaces + gaps/step(9) + two spaces +
        # mean us(8) + two spaces + [family] kernel: the idle ms cell is [2:11]. A kept None
        # row prints fmt(None)'s dash field there, never a number.
        row_lines = [line for line in text.split("\n") if kernel in line]
        self.assertEqual(len(row_lines), 1)
        self.assertEqual(row_lines[0][2:11], fmt_none_field(9))

    def test_a_known_idle_ms_row_and_the_mean_us_column(self):
        # The mean-us cell of a gap row is the per-gap average: idle_ms is PER STEP ms
        # (L337 per(total), L306), count is the whole-window gap count (L336), so
        # 1000 * idle_ms * steps / count. On this summary: idle_ms 2.743859, count 20,
        # steps 20 -> 2743.859 us; without the steps factor the same inputs read 137.2.
        text = run("--summary", str(ANALYSIS / "c16-k16-steady.json"), "--count", "0")
        row = self.report["gaps"][0]
        mean_us = 1000 * row["idle_ms"] * self.report["steps"]["count"] / row["count"]
        # This summary: idle_ms 0.1083 ms per step, 8 gaps in the window, 79 steps ->
        # 1000 * 0.1083 * 79 / 8 = 1069.4 us a gap (without the steps factor: 13.5).
        self.assertEqual((row["before"][:90], round(row["idle_ms"], 4), row["count"], self.report["steps"]["count"]),
                         (self.report["gaps"][0]["before"][:90], 0.1083, 8, 79))
        self.assertEqual(round(mean_us, 1), 1069.4)
        # The mean cell is width 8, one decimal: 1069.4 right-aligned in 8 (the row's third
        # field, [24:32] by the same layout as above).
        self.assertIn(f"{mean_us:8.1f}", text)
        # Guarded cells: count 0 divides nothing (steps*idle*1000/0) and a None idle
        # multiplies nothing — both mean cells are fmt(None)'s dash, the rows themselves
        # stay. steps is 79 here, so None steps is the other test's row-level case.
        neutered = dict(self.report, gaps=[dict(row, count=0),
                                            dict(row, idle_ms=None)])
        kernel = row["before"][:90]
        rows = [line for line in step_cost.render_single(neutered, 0).split("\n") if kernel in line]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][2:11], step_cost.fmt(row["idle_ms"], 9))
        self.assertEqual(rows[0][24:32], fmt_none_field(8))
        self.assertEqual(rows[1][2:11], fmt_none_field(9))
        self.assertEqual(rows[1][24:32], fmt_none_field(8))
        # The acceptance trace (2026-09-24 kk-speed-tuning profile-c1 rank0, steps 20): its
        # first gap row is idle_ms 2.743859 ms over 20 gaps -> 1000 * 2.743859 * 20 / 20 =
        # 2743.9 us a gap (without the steps factor: 137.2, twenty times less). TRACES[0]
        # would name the other run (improvement-leads sorts first), so the trace is named.
        first = next((ROOT / "experiments" / "2026-09-24-kk-speed-tuning" / "runs" / "profile-c1").glob("*.pt.trace.json.gz"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kk.json"
            with contextlib.redirect_stdout(io.StringIO()):
                step_cost.main(["--trace", str(first), "--json", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((report["steps"]["count"], report["gaps"][0]["idle_ms"], report["gaps"][0]["count"]),
                         (20, 2.743859130859375, 20))
        text = run("--trace", str(first), "--count", "0")
        self.assertIn("  2743.9  ", text)


if __name__ == "__main__":
    unittest.main()
