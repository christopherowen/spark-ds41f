#!/usr/bin/env python3
"""Run a release-test manifest inside the image and keep every test's outcome.

usage: release_test_runner.py MANIFEST.json OUT_DIR

The manifest's ``deselect`` node ids (each with its reason) are left out of their files.

Files run in chunks of CHUNK per pytest process (one interpreter start per chunk), each with
CHUNK_TIMEOUT. A chunk that times out, crashes or leaves no JUnit report is rerun file by
file with FILE_TIMEOUT, so a hang or a crash costs only its own file. OUT_DIR gets
results.jsonl (counts, passed ids, skips with reasons and failures per file) and JUnit reports.
stdout ends with FAILED lines and a pytest-style summary, which the lab's exit verdict reads;
the gate requires at least one pass per selected file and no failures or errors.
"""
import ast
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

CHUNK, CHUNK_TIMEOUT, FILE_TIMEOUT = 10, 1800, 600
BASETEMP = "/c/pytest-tmp-release"
PKG_PREFIX = "packages/spark_ds41/"
CANDIDATE_PKG_ROOT = Path("/opt/spark-ds41f/candidate/spark_ds41")


DESELECT: list[str] = []


def root_for_group(is_pkg: bool) -> Path:
    if not is_pkg:
        return Path.cwd()
    if CANDIDATE_PKG_ROOT.is_dir():
        return CANDIDATE_PKG_ROOT
    local = Path.cwd().parent / "spark_ds41"
    if local.is_dir():
        return local
    return Path.cwd() / "packages/spark_ds41"


def to_local(path: str, is_pkg: bool) -> str:
    return path[len(PKG_PREFIX):] if is_pkg and path.startswith(PKG_PREFIX) else path


def pytest(paths, out: Path, tag: str, timeout: int, cwd: Path | None = None, prefix: str = ""
           ) -> tuple[object, Path, float, str]:
    report = out / f"{tag}.xml"
    report.unlink(missing_ok=True)
    local_paths = [p[len(prefix):] if prefix and p.startswith(prefix) else p for p in paths]
    deselect = []
    for node in DESELECT:
        file_part, sep, rest = node.partition("::")
        if sep and file_part in paths:
            local_file = file_part[len(prefix):] if prefix and file_part.startswith(prefix) else file_part
            deselect.extend(("--deselect", f"{local_file}::{rest}"))
    command = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", *deselect,
               "-p", "tblib_stub", "-p", "offline_skip", "-p", "deepseek_models",
               "--continue-on-collection-errors",
               "-o", "junit_family=xunit1", "-o", "faulthandler_timeout=300",
               "--junitxml", str(report), "--basetemp", f"{BASETEMP}/{tag}", *local_paths]
    started = time.time()
    try:
        process = subprocess.run(command, timeout=timeout, cwd=cwd, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
        code, tail = process.returncode, process.stdout[-3000:]
    except subprocess.TimeoutExpired as expired:
        output = expired.stdout or b""
        code = "timeout"
        tail = (output.decode(errors="replace") if isinstance(output, bytes) else output)[-3000:]
    return code, report, time.time() - started, tail


def outcomes(report: Path, prefix: str = "", files: list[str] | None = None
             ) -> dict[str, list[dict]]:
    """Per test file, each test case: id, outcome, seconds, message."""
    by_file: dict[str, list[dict]] = {}
    selected = {}
    for name in files or ():
        local = (name[len(prefix):] if prefix and name.startswith(prefix) else name).replace("\\", "/")
        selected[local.removesuffix(".py").replace("/", ".")] = name
    modules = sorted(selected, key=len, reverse=True)
    for case in ET.parse(report).getroot().iter("testcase"):
        classname = case.get("classname", "")
        raw = (case.get("file") or classname.replace(".", "/") + ".py").replace("\\", "/")
        path = f"{prefix}{raw}" if prefix and not raw.startswith(prefix) else raw
        # xunit1 puts the class in classname, not in name. Two classes in the
        # same file may use the same method name and parameter id. Inherited
        # test methods carry the defining module in `file` and the collected
        # module in `classname`, so prefer the selected module when it matches.
        module = raw.removesuffix(".py").replace("/", ".")
        name = case.get("name", "")
        collected = next((m for m in modules if classname == m or classname.startswith(m + ".")), None)
        if collected is not None:
            path = selected[collected]
            if classname != collected:
                name = classname[len(collected) + 1:].replace(".", "::") + "::" + name
        elif classname.startswith(module + "."):
            name = classname[len(module) + 1:].replace(".", "::") + "::" + name
        test_id = f"{path}::{name}"
        outcome, message = "passed", ""
        for kind in ("failure", "error", "skipped"):
            node = case.find(kind)
            if node is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[kind]
                message = node.get("message") or ""
                if kind == "skipped" and not classname and message == "collection skipped":
                    # pytest.importorskip at module scope emits one file-level
                    # case. Its element text is a tuple whose last item holds
                    # the dependency reason; older releases may use plain text.
                    test_id = path
                    text = node.text or ""
                    try:
                        parts = ast.literal_eval(text)
                    except (ValueError, SyntaxError):
                        parts = None
                    if isinstance(parts, tuple) and len(parts) >= 3 and isinstance(parts[-1], str):
                        message = parts[-1]
                    else:
                        message = text or message
                elif kind == "skipped":
                    message = message or node.text or ""
                elif message:
                    message = message.splitlines()[0][:300]
                break
        by_file.setdefault(path, []).append({
            "id": test_id, "outcome": outcome,
            "seconds": float(case.get("time") or 0), "message": message})
    return by_file


def summarize(path: str, cases: list[dict], seconds: float, status: str = "") -> dict:
    counts = {k: sum(c["outcome"] == k for c in cases) for k in ("passed", "failed", "error", "skipped")}
    if not status:
        if counts["failed"] or counts["error"]:
            status = "fail"
        elif not counts["passed"]:
            status = "all skipped" if cases else "no tests"
        else:
            status = "ok"
    return {"file": path, "status": status,
            "seconds": round(seconds, 1), **counts,
            "passed_ids": [c["id"] for c in cases if c["outcome"] == "passed"],
            "skips": [{"id": c["id"], "reason": c["message"]} for c in cases if c["outcome"] == "skipped"],
            "failures": [{"id": c["id"], "outcome": c["outcome"], "message": message_of(c)}
                         for c in cases if c["outcome"] in ("failed", "error")]}


def message_of(case: dict) -> str:
    return case["message"]


def newly_skipped(results: list[dict], reference_passed: list[str]) -> list[dict]:
    prior = set(reference_passed)
    changes = []
    for row in results:
        for skip in row["skips"]:
            if skip["id"] == row["file"]:
                # Collection stopped before pytest could emit individual ids.
                changes.extend({"id": name, "reason": skip["reason"], "collection": True}
                               for name in reference_passed if name.startswith(row["file"] + "::"))
            elif skip["id"] in prior:
                changes.append(skip)
    return changes


def main(manifest_path: str, out_dir: str) -> int:
    manifest = json.loads(Path(manifest_path).read_text())
    files = sorted(manifest["files"])
    DESELECT[:] = sorted(manifest.get("deselect", {}))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # pytest creates --basetemp itself but not its parent.
    Path(BASETEMP).mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    groups = [
        (False, "", [f for f in files if not f.startswith(PKG_PREFIX)]),
        (True, PKG_PREFIX, [f for f in files if f.startswith(PKG_PREFIX)]),
    ]
    chunk_id = 0
    for is_pkg, prefix, group_files in groups:
        if not group_files:
            continue
        group_cwd = root_for_group(is_pkg)
        for start in range(0, len(group_files), CHUNK):
            batch = group_files[start:start + CHUNK]
            chunk = [f for f in batch if (group_cwd / to_local(f, is_pkg)).exists()]
            results += [summarize(f, [], 0, "missing") for f in batch
                        if not (group_cwd / to_local(f, is_pkg)).exists()]
            if not chunk:
                continue
            tag = f"chunk{chunk_id:03d}"
            chunk_id += 1
            code, report, seconds, tail = pytest(chunk, out, tag, CHUNK_TIMEOUT, cwd=group_cwd, prefix=prefix)
            if code in (0, 1, 5) and report.exists():
                found = outcomes(report, prefix=prefix, files=chunk)
                for f in chunk:
                    cases = found.get(f, [])
                    results.append(summarize(f, cases, sum(c["seconds"] for c in cases)))
                print(f"chunk {tag[5:]}: exit {code}, {seconds:.0f} s", flush=True)
                continue
            print(f"chunk {tag[5:]}: exit {code} after {seconds:.0f} s; rerunning file by file",
                  flush=True)
            for index, f in enumerate(chunk):
                code, report, seconds, tail = pytest([f], out, f"{tag}-{index:02d}",
                                                     FILE_TIMEOUT, cwd=group_cwd, prefix=prefix)
                if code in (0, 1, 5) and report.exists():
                    cases = outcomes(report, prefix=prefix, files=[f]).get(f, [])
                    results.append(summarize(f, cases, seconds))
                else:
                    status = "timeout" if code == "timeout" else f"crash (exit {code})"
                    results.append({**summarize(f, [], seconds, status),
                                    "tail": tail.splitlines()[-15:]})
                print(f"  {f}: {results[-1]['status']} ({seconds:.0f} s)", flush=True)
    with (out / "results.jsonl").open("w") as handle:
        for record in results:
            handle.write(json.dumps(record) + "\n")
    totals = {k: sum(r[k] for r in results) for k in ("passed", "failed", "error", "skipped")}
    broken = [r for r in results if r["status"] != "ok"]
    print(f"\n{len(results)} files, {sum(r['seconds'] for r in results):.0f} s of tests; "
          f"{len(broken)} files not ok: " + ", ".join(
              f"{s}: {sum(r['status'] == s for r in broken)}" for s in sorted({r['status'] for r in broken})))
    for record in results:
        for failure in record["failures"]:
            print(f"{'FAILED' if failure['outcome'] == 'failed' else 'ERROR'} {failure['id']} - "
                  f"{failure['message'][:200]}")
        if record["status"] != "ok" and not record["failures"]:
            print(f"ERROR {record['file']} - {record['status']}")
    if "reference_passed" in manifest:
        print("RELEASE_TEST_NEW_SKIPS " + json.dumps(newly_skipped(results, manifest["reference_passed"])))
    # As pytest's summary: zero counts are left out (the lab's verdict reads "N failed").
    print(", ".join(f"{totals[k]} {name}" for k, name in (
        ("failed", "failed"), ("passed", "passed"), ("skipped", "skipped"), ("error", "errors"))
        if totals[k]) or "no tests ran")
    return 0 if results and not broken else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
