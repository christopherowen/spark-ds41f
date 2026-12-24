#!/usr/bin/env python3
"""The vLLM tests a release runs: selection, and the bundle that runs them.

usage:
  release_tests.py select VLLM_REPO BASE HEAD OUT.json
  release_tests.py check VLLM_REPO BASE HEAD [CONFIG]
  release_tests.py gate VLLM_REPO HEAD OUT.json [CONFIG]
  release_tests.py bundle MANIFEST.json IMAGE BUNDLE_DIR LABEL [REFERENCE.jsonl]

``select`` lists the DeepSeek V4.1 Flash deployment's test files: those of its stack, by path
(DeepSeek V4.1, TileLang, Engram, DSpark and the DFlash base it uses, CED, kernel
preparation and startup, the JIT monitor, RoCE collectives), and every test file the release's
patch series (BASE..HEAD) adds or changes. Each file records why it was selected. Upstream
tests outside the stack are not this deployment's to run.

``check`` classifies every selected file with config/release-tests.json: ``gate`` (exact
paths: the release runs them and must pass), ``periodic`` or ``excluded`` (paths or globs, each
with its reason). It fails on a selected file the config does not classify, a gate file that
also matches a periodic or excluded pattern, and a gate file missing at HEAD, so a new or
changed test is triaged rather than silently skipped.

``gate`` writes the manifest of the config's gate files at HEAD, with the config's
``deselect`` node ids (tests of gate files left out, each with its reason).

``bundle`` writes a kernel-lab bundle that runs the manifest's files in the image with
``release_test_runner.py``: chunks of files per pytest process, each with a timeout, a chunk
that times out or crashes rerun file by file, every test's outcome kept as JSON lines under
/c/release-tests/LABEL, and a pytest-style summary for the lab's exit verdict. Supply a
previous results.jsonl to list previously passing tests that now skip.
"""
import fnmatch
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = ROOT / "config/release-tests.json"
PACKAGE_TESTS = ROOT / "packages/spark_ds41/tests"
STACK = re.compile(
    r"v4_1|v41|ds41|deepseek_v4|tilelang|engram|dspark|dflash|test_ced|_ced_|"
    r"startup_rendezvous|prepare_kernels|jit_monitor|sparknet|roce_|_roce",
    re.IGNORECASE,
)


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True,
                          text=True).stdout


def test_files(repo: str, head: str) -> list[str]:
    return [line for line in git(repo, "ls-tree", "-r", "--name-only", head, "tests").split()
            if Path(line).name.startswith("test_") and line.endswith(".py")]


def package_test_files(pkg_tests: Path | None = PACKAGE_TESTS) -> list[str]:
    if pkg_tests is None or not pkg_tests.is_dir():
        return []
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in pkg_tests.rglob("test_*.py")
        if p.is_file()
    )


def seam_mirror_candidates(vllm_path: str) -> set[str]:
    """Mirror upstream test paths for a modified ``vllm/.../*.py`` source module."""
    if not vllm_path.startswith("vllm/") or not vllm_path.endswith(".py"):
        return set()
    rel = Path(vllm_path[len("vllm/"):])
    stem = rel.parent.name if rel.stem == "__init__" else rel.stem
    if not stem or stem == "vllm":
        return set()
    parent = rel.parent.parent if rel.stem == "__init__" else rel.parent
    parts = list(parent.parts)
    mirrors = {
        (Path("tests") / parent / f"test_{stem}.py").as_posix(),
        f"tests/test_{stem}.py",
    }
    # vLLM test directories with trailing underscores or shortened V1 paths.
    if parts[:1] == ["tokenizers"]:
        mirrors.add((Path("tests/tokenizers_") / Path(*parts[1:]) / f"test_{stem}.py").as_posix())
    if parts[:1] == ["utils"]:
        mirrors.add((Path("tests/utils_") / Path(*parts[1:]) / f"test_{stem}.py").as_posix())
    if parts[:3] == ["v1", "core", "sched"]:
        mirrors.add((Path("tests/v1/core") / Path(*parts[3:]) / f"test_{stem}.py").as_posix())
    if parts[:3] == ["v1", "worker", "gpu"]:
        mirrors.add((Path("tests/v1/worker") / f"test_gpu_{stem}.py").as_posix())
        mirrors.add((Path("tests/v1/worker") / f"test_{stem}.py").as_posix())
    if parts[:4] == ["v1", "worker", "gpu", "spec_decode"]:
        mirrors.add((Path("tests/v1/spec_decode") / f"test_{stem}.py").as_posix())
    return mirrors


def candidates(repo: str, base: str, head: str, pkg_tests: Path | None = PACKAGE_TESTS
               ) -> dict[str, list[str]]:
    """Each selected test file at HEAD (and in packages/spark_ds41/tests) with selection reasons."""
    changed = set(git(repo, "diff", "--name-only", "--diff-filter=AMR", base, head).split())
    seam_mirrors: set[str] = set()
    for mod in changed:
        seam_mirrors.update(seam_mirror_candidates(mod))
    files: dict[str, list[str]] = {}
    for path in test_files(repo, head):
        reasons = (["stack"] if STACK.search(path) else []) + (
            ["changed by the series"] if path in changed else []) + (
            ["covers modified vllm module"] if path in seam_mirrors else [])
        if reasons:
            files[path] = reasons
    for path in package_test_files(pkg_tests):
        files[path] = ["spark_ds41 package"]
    return files


def select(repo: str, base: str, head: str, out: str) -> None:
    files = candidates(repo, base, head)
    manifest = {"repo": repo, "base": base, "head": git(repo, "rev-parse", head).strip(),
                "files": files}
    Path(out).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    counts: dict[str, int] = {}
    for reasons in files.values():
        for reason in reasons:
            counts[reason] = counts.get(reason, 0) + 1
    print(f"{len(files)} test files: {counts}")


def load_config(path: Path | str = CONFIG) -> dict[str, dict[str, str]]:
    config = json.loads(Path(path).read_text())
    for kind in ("gate", "periodic", "excluded"):
        entries = config.get(kind)
        if not isinstance(entries, dict):
            raise ValueError(f"{path}: {kind} must map paths to reasons")
        for key, reason in entries.items():
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{path}: {kind} {key} has no reason")
            if kind == "gate" and any(c in key for c in "*?["):
                raise ValueError(f"{path}: gate entries are exact paths, not {key}")
    deselect = config.setdefault("deselect", {})
    for node, reason in deselect.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{path}: deselect {node} has no reason")
        if node.split("::")[0] not in config["gate"] or "::" not in node:
            raise ValueError(f"{path}: deselect {node} is not a test of a gate file")
    return config


def classify(path: str, config: dict[str, dict[str, str]]) -> list[str]:
    """The classes whose entries match ``path`` (exactly one when it is triaged)."""
    found = ["gate"] if path in config["gate"] else []
    found += [kind for kind in ("periodic", "excluded")
              if any(fnmatch.fnmatchcase(path, pattern) for pattern in config[kind])]
    return found


def available_test_files(repo: str, head: str, pkg_tests: Path | None = PACKAGE_TESTS) -> set[str]:
    return set(test_files(repo, head)) | set(package_test_files(pkg_tests))


def check(repo: str, base: str, head: str, config_path: str = str(CONFIG),
          pkg_tests: Path | None = PACKAGE_TESTS) -> int:
    config = load_config(config_path)
    selected = candidates(repo, base, head, pkg_tests=pkg_tests)
    at_head = available_test_files(repo, head, pkg_tests=pkg_tests)
    problems = []
    for path, reasons in sorted(selected.items()):
        classes = classify(path, config)
        if not classes:
            problems.append(f"unclassified: {path} ({'; '.join(reasons)})")
        elif len(classes) > 1:
            problems.append(f"ambiguous: {path} matches {', '.join(classes)}")
    problems += [f"gate file missing at {head}: {path}" for path in sorted(config["gate"])
                 if path not in at_head]
    counts = {kind: sum(classify(p, config)[:1] == [kind] for p in selected)
              for kind in ("gate", "periodic", "excluded")}
    print(f"{len(selected)} selected test files: {counts}; {len(problems)} problems")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


def gate(repo: str, head: str, out: str, config_path: str = str(CONFIG),
         pkg_tests: Path | None = PACKAGE_TESTS) -> int:
    config = load_config(config_path)
    at_head = available_test_files(repo, head, pkg_tests=pkg_tests)
    missing = sorted(set(config["gate"]) - at_head)
    if missing:
        raise SystemExit("gate files missing at " + head + ": " + ", ".join(missing))
    manifest = {"repo": repo, "head": git(repo, "rev-parse", head).strip(),
                "files": {path: [reason] for path, reason in sorted(config["gate"].items())},
                "deselect": dict(sorted(config["deselect"].items()))}
    Path(out).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"{len(manifest['files'])} gate files")
    return 0


PLUGINS = ("release_test_runner.py", "tblib_stub.py", "offline_skip.py", "deepseek_models.py")
RECIPE = HERE.parent / "config/cluster.json"


def served_model(recipe: str = str(RECIPE)) -> tuple[list[list[str]], str]:
    """The recipe's served checkpoint as bundle mounts (``~`` for ``{home}``, which the lab
    expands on the node) and its path in the container, as serving mounts it."""
    sys.path.insert(0, str(HERE))
    import recipe as recipe_module  # noqa: E402  (scripts/recipe.py)
    mounts, path = recipe_module.model_mounts(json.loads(Path(recipe).read_text()))
    return [[source.replace("{home}", "~"), destination] for source, destination, _ in mounts], path


def reference_passes(reference: str) -> list[str]:
    """Count-only receipts cannot identify which tests passed."""
    passed = set()
    for line in Path(reference).read_text().splitlines():
        row = json.loads(line)
        ids = row.get("passed_ids")
        if not isinstance(ids, list) or len(ids) != row["passed"]:
            raise ValueError(f"{reference}: missing or incomplete passed_ids for {row['file']}")
        passed.update(ids)
    if not passed:
        raise ValueError(f"{reference}: no passing tests to compare")
    return sorted(passed)


def bundle(manifest: str, image: str, bundle_dir: str, label: str, reference: str | None = None) -> None:
    target = Path(bundle_dir)
    target.mkdir(parents=True, exist_ok=True)
    if reference is None:
        shutil.copyfile(manifest, target / "manifest.json")
    else:
        selection = json.loads(Path(manifest).read_text())
        selection["reference_passed"] = reference_passes(reference)
        (target / "manifest.json").write_text(json.dumps(selection, indent=1, sort_keys=True) + "\n")
    for name in PLUGINS:
        shutil.copyfile(HERE / "release_tests" / name, target / name)
    # deepseek_models.py: upstream tests' stand-in hub models resolve to the served
    # checkpoint's config and tokenizer, mounted read-only as serving mounts it.
    model_mounts, model_path = served_model()
    candidate = {
        "description": f"Release tests ({label}): the manifest's vLLM and spark_ds41 test files in the image, "
                       "chunked with timeouts; per-test outcomes under /c/release-tests.",
        "image": image,
        # Tests set what they need: the deployment's environment (the kernel family,
        # DSpark cost curves, carve-out) changes what modules do at import.
        "env": {"HF_HUB_OFFLINE": "1", "PYTHONPATH": "/b:/opt/spark-ds41f/candidate/vllm",
                "TILELANG_CACHE_DIR": "/c/tilelang-release-tests",
                # Disk Engram rows and the direct loader's checkpoints need O_DIRECT on
                # a real filesystem (the image's overlay refuses it).
                "ENGRAM_ROWS_TEST_DIR": "/c/engram-rows-test",
                "DIRECT_IO_TEST_DIR": "/c/direct-io-test",
                "READER_TEST_DIR": "/c",
                "DS41F_SNAPSHOT": model_path},
        # Under the image's own source root (scripts/lab.py, image_source_root).
        "workdir": "vllm",
        # The disk Engram reader and the direct loader use io_uring, which Docker's
        # default seccomp profile refuses; serving allows it.
        "io_uring": True,
        "argv": ["/b/release_test_runner.py", "/b/manifest.json", f"/c/release-tests/{label}"],
        "verdict": "exit",
        "mounts": [[name, f"/b/{name}"] for name in ("manifest.json", *PLUGINS)] + model_mounts,
    }
    (target / "candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")
    print(f"bundle {target}: {len(json.loads(Path(manifest).read_text())['files'])} files")


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    code = {"select": select, "check": check, "gate": gate, "bundle": bundle}[command](*arguments)
    sys.exit(code or 0)
