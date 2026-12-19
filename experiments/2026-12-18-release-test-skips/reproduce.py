#!/usr/bin/env python3
"""Reproduce the four-file original-vs-revised release-runner check.

usage: reproduce.py PYTEST_842_DIR [WORK_DIR]

PYTEST_842_DIR contains pytest 8.4.2, for example:
  python -m pip install --target <TEMP>/pytest842 pytest==8.4.2
WORK_DIR holds the fixture and reports and defaults to a fresh directory under the
system temp dir. Run from anywhere; the repo is found relative to this file.
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE_COMMIT = "cba3ceef871fff45c754eecf157fbbf11ce24943"
FIXTURE_FILES = {
    "test_pass.py": (
        "def test_one():\n"
        "    assert True\n"
        "\n"
        "\n"
        "def test_two():\n"
        "    assert 1 + 1 == 2\n"
    ),
    "test_skip.py": (
        "import pytest\n"
        "\n"
        "\n"
        "@pytest.mark.skip(reason=\"fixture skip\")\n"
        "def test_skipped():\n"
        "    pass\n"
    ),
    "test_importorskip.py": (
        "import pytest\n"
        "\n"
        "pytest.importorskip(\"nonexistent_module_xyz\")\n"
    ),
    "test_empty.py": "",
}
MANIFEST = {"files": ["test_pass.py", "test_skip.py", "test_importorskip.py", "test_empty.py"]}


def load_runner(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def in_repo(path: Path) -> bool:
    resolved = path.resolve()
    return resolved == REPO or REPO in resolved.parents


def run(label: str, runner_path: Path, fixture: Path, work: Path, scripts: Path,
        pytest_dir: Path) -> None:
    out = work / f"out-{label}"
    basetemp = work / f"basetemp-{label}"
    for path in (out, basetemp):
        if path.exists():
            shutil.rmtree(path)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(pytest_dir), str(scripts), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    runner = load_runner(f"runner_{label}", runner_path)
    runner.BASETEMP = str(basetemp)
    os.chdir(fixture)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = runner.main(str(fixture / "manifest.json"), str(out))
    print(f"=== {label} ===")
    print(f"exit: {code}")
    print("stdout:")
    print(buffer.getvalue().rstrip("\n"))
    print("results.jsonl:")
    print((out / "results.jsonl").read_text(encoding="utf-8").rstrip("\n"))


def main(argv: list[str]) -> int:
    if not 1 <= len(argv) <= 2:
        print(__doc__.strip())
        return 2
    pytest_dir = Path(argv[0]).resolve()
    if not (pytest_dir / "pytest").is_dir():
        print(f"no pytest package under {pytest_dir}", file=sys.stderr)
        return 2
    if len(argv) == 2:
        work = Path(argv[1]).resolve()
    else:
        parent = Path(tempfile.gettempdir()).resolve()
        if in_repo(parent):
            print("WORK_DIR must be outside the repository", file=sys.stderr)
            return 2
        work = Path(tempfile.mkdtemp(prefix="ds41f-release-", dir=str(parent))).resolve()
    if in_repo(work):
        print("WORK_DIR must be outside the repository", file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)
    fixture = work / "fixture"
    original = work / "original_runner.py"
    cleanup = [work / f"{kind}-{label}" for kind in ("out", "basetemp")
               for label in ("original", "revised")]
    destinations = [fixture, original, *cleanup,
                    *(fixture / name for name in (*FIXTURE_FILES, "manifest.json"))]
    for path in destinations:
        if path.is_symlink() or in_repo(path):
            print(f"refusing symlinked or in-repository destination {path}", file=sys.stderr)
            return 2
        if path in cleanup and path.resolve() in REPO.parents:
            print(f"refusing cleanup of repository ancestor {path}", file=sys.stderr)
            return 2
    fixture.mkdir(parents=True, exist_ok=True)
    for name, content in FIXTURE_FILES.items():
        (fixture / name).write_text(content, encoding="utf-8")
    (fixture / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    original.write_text(subprocess.run(
        ["git", "show", f"{BASE_COMMIT}:scripts/release_tests/release_test_runner.py"],
        cwd=REPO, check=True, capture_output=True, text=True).stdout, encoding="utf-8")
    scripts = REPO / "scripts/release_tests"
    run("original", original, fixture, work, scripts, pytest_dir)
    run("revised", scripts / "release_test_runner.py", fixture, work, scripts, pytest_dir)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.exit(main(sys.argv[1:]))
