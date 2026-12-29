"""Guard against copying or reading mapped checkpoint files straight onto the GPU.

On GB10 with 64 KiB pages, a GPU read fault or direct device copy out of a file-backed
mapping (such as ``safetensors.safe_open(..., device="cuda")``, ``get_tensor().to("cuda")``
without ``.clone()`` in ordinary CPU memory first, or the retired ``MappedTable``) can
trigger an endless GPU translation-fault storm (vLLM patch 0147; docs/memory-management.md).
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".git", ".work", "__pycache__", ".pytest_cache"}


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _contains_mmap_read(node: ast.AST, mmap_vars: set[str]) -> bool:
    """Whether ``node`` derives directly from ``get_tensor``/``get_slice`` without ``.clone()``."""
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name == "clone":
            return False
        if name in {"get_tensor", "get_slice"}:
            return True
        if isinstance(node.func, ast.Attribute) and name in {
            "contiguous",
            "view",
            "reshape",
            "float",
            "half",
            "bfloat16",
            "int",
            "long",
        }:
            return _contains_mmap_read(node.func.value, mmap_vars)
    if isinstance(node, ast.Subscript):
        return _contains_mmap_read(node.value, mmap_vars)
    if isinstance(node, ast.Name):
        return node.id in mmap_vars
    return False


def scan_source(source: str, label: str = "<snippet>") -> list[str]:
    """Return violations found in one Python file's AST."""
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError:
        return []

    violations: list[str] = []
    mmap_vars: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "mapped_table" in node.module:
            violations.append(f"{label}:{node.lineno}: imports retired mapped_table")
        elif isinstance(node, ast.Assign):
            if _contains_mmap_read(node.value, mmap_vars):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        mmap_vars.add(target.id)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name == "MappedTable":
            violations.append(f"{label}:{node.lineno}: instantiates MappedTable")
        elif name == "safe_open" and not (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "instanttensor"
        ):
            # Positional device is the 3rd argument: safe_open(filename, framework, device)
            device_arg = node.args[2] if len(node.args) >= 3 else None
            for kw in node.keywords:
                if kw.arg == "device":
                    device_arg = kw.value
            if device_arg is not None:
                if not (
                    isinstance(device_arg, ast.Constant)
                    and device_arg.value == "cpu"
                ):
                    violations.append(
                        f"{label}:{node.lineno}: safe_open device must be 'cpu', got {ast.unparse(device_arg)}"
                    )
        elif (
            isinstance(node.func, ast.Attribute)
            and name in {"to", "cuda"}
            and _contains_mmap_read(node.func.value, mmap_vars)
        ):
            # Allow pure dtype casts on CPU such as .to(torch.float32) or .to(dtype) when no device is passed
            moves_device = name == "cuda"
            if name == "to":
                for kw in node.keywords:
                    if kw.arg == "device":
                        moves_device = True
                for arg in node.args:
                    text = ast.unparse(arg)
                    if not (
                        text.startswith("torch.")
                        or text in {"dtype", "out_dtype"}
                    ):
                        moves_device = True
            if moves_device:
                violations.append(
                    f"{label}:{node.lineno}: copies mapped safetensors view to device without .clone() first"
                )

    return violations


class MappedFileGpuCopyGuardTests(unittest.TestCase):
    def test_detector_catches_direct_mapped_gpu_copies(self) -> None:
        bad_device = 'with safe_open("a.safetensors", "pt", device="cuda") as f:\n    w = f.get_tensor("w")\n'
        self.assertTrue(scan_source(bad_device))

        bad_to = (
            'with safe_open("a.safetensors", "pt", device="cpu") as f:\n'
            '    s = f.get_slice("w")\n'
            '    w = s[:128].contiguous().to("cuda")\n'
        )
        self.assertTrue(scan_source(bad_to))

        good_clone = (
            'with safe_open("a.safetensors", "pt", device="cpu") as f:\n'
            '    s = f.get_slice("w")\n'
            '    w = s[:128].clone().to("cuda")\n'
        )
        self.assertEqual(scan_source(good_clone), [])

    def test_repository_has_no_direct_mapped_file_gpu_copies(self) -> None:
        violations: list[str] = []
        for path in sorted(ROOT.rglob("*.py")):
            rel = path.relative_to(ROOT)
            if any(part in SKIP_PARTS for part in rel.parts):
                continue
            if rel.as_posix() == "tests/test_mapped_file_gpu_copies.py":
                continue
            source = path.read_text(encoding="utf-8", errors="ignore")
            if "safe_open" not in source and "MappedTable" not in source and "mapped_table" not in source:
                continue
            violations.extend(scan_source(source, rel.as_posix()))
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
