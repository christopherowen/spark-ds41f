#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU screen for prefill mHC read-ahead (bbeae384de6):
1. Compile project_streams_chunk with read_ahead=0 and read_ahead=3 across serving
   modes/bands, inspect every compiled cubin via cuobjdump -res-usage and -sass,
   and assert REG <= 255, STACK == 0, LOCAL == 0, and 0 spill LDL/STL instructions.
2. Run pytest on test_deepseek_v41_tilelang_mhc.py (including test_read_ahead_changes_no_bits).
3. Time the 512-row launch alone with cold 64 MiB L2 flushes (40 interleaved ABBA pairs)
   and report whether read-ahead saves >= 10 us.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import torch

from spark_ds41.tilelang import mhc as mhc_module

DEVICE = "cuda"
HIDDEN = 5120
BLOCK_H = mhc_module.BLOCK_H
MIXES = mhc_module.MIXES
SPLITS = HIDDEN // BLOCK_H


def inspect_cubin(so_path: Path) -> list[dict]:
    res = subprocess.run(
        ["cuobjdump", "-res-usage", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    dis = subprocess.run(
        ["nvdisasm", str(so_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    sass = dis.stdout if dis.returncode == 0 else ""
    spill_ops = len(re.findall(r"\b(?:LDL|STL)\b", sass))
    meta_path = so_path.parent / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    functions = []
    cur_fn = None
    for line in res.splitlines():
        m_fn = re.search(r"Function\s+(\S+):", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        m_reg = re.search(
            r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", line
        )
        if m_reg and cur_fn:
            functions.append(
                {
                    "function": cur_fn,
                    "reg": int(m_reg.group(1)),
                    "stack": int(m_reg.group(2)),
                    "shared": int(m_reg.group(3)),
                    "local": int(m_reg.group(4)),
                    "sass_ldl_stl": spill_ops,
                    "metadata": meta,
                    "so": str(so_path),
                }
            )
            cur_fn = None
    return functions


def make_inputs(mode: str, world: int, bands: int, total: int, seed: int = 41):
    gen = torch.Generator(DEVICE).manual_seed(seed)

    def draw(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=gen, device=DEVICE).to(dtype)

    bf16 = torch.bfloat16
    if mode == "pre":
        x = draw(1, total, HIDDEN, dtype=bf16)
    elif bands > 1:
        x = draw(bands, world, total, HIDDEN // bands, dtype=bf16)
    else:
        x = draw(world, total, HIDDEN, dtype=bf16)
    residual = draw(total, 4 * HIDDEN, dtype=bf16)
    post = draw(total, 4)
    comb = draw(total, 4, 4)
    pre = draw(total, 4)
    fn = draw(MIXES, 4 * HIDDEN)
    return x, residual, post, comb, pre, fn


def compile_and_check_registers() -> list[dict]:
    import shutil

    cache_root = Path(os.environ.get("TILELANG_CACHE_DIR", "/c/tilelang-mhc-read-ahead-probe"))
    shutil.rmtree(cache_root, ignore_errors=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    variants = [
        ("post_pre", 4, 1),
        ("post_pre", 4, 4),
        ("post_pre", 4, 5),
        ("post_pre", 4, 10),
        ("pre", 1, 1),
    ]
    records = []
    for mode, world, bands in variants:
        x, residual, post, comb, pre, fn = make_inputs(mode, world, bands, 1024)
        out = torch.zeros_like(residual)
        views = (
            torch.zeros((512, SPLITS, MIXES), device=DEVICE),
            torch.zeros((512, SPLITS), device=DEVICE),
            torch.zeros((512, HIDDEN), dtype=torch.bfloat16, device=DEVICE),
            torch.zeros((512, SPLITS), device=DEVICE),
        )
        tail = (0, 0, bands) if bands > 1 else (0,)
        for ra in (0, mhc_module._PREFILL_READ_AHEAD_TILES):
            before = set(cache_root.rglob("*.cubin"))
            kernel = mhc_module.project_streams_chunk(
                HIDDEN, world=world, bands=bands, mode=mode, read_ahead=ra
            )
            kernel(x, residual, post, comb, pre, fn, out, *views, *tail)
            torch.cuda.synchronize()
            after = set(cache_root.rglob("*.cubin"))
            new_cubins = sorted(after - before)
            cubin_infos = []
            for cb in new_cubins:
                cubin_infos.extend(inspect_cubin(cb))
            rec = {
                "mode": mode,
                "world": world,
                "bands": bands,
                "read_ahead": ra,
                "cubins": cubin_infos,
            }
            print("MHC_REG_USAGE " + json.dumps(rec, sort_keys=True), flush=True)
            for info in cubin_infos:
                if info["stack"] > 0 or info["local"] > 0 or info["sass_ldl_stl"] > 0:
                    raise SystemExit(
                        f"SPILL DETECTED in {rec}: {info}"
                    )
                if info["reg"] > 255:
                    raise SystemExit(f"INVALID REG COUNT in {rec}: {info}")
            records.append(rec)
    return records


def time_512_row_launches() -> list[dict]:
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=DEVICE)

    def launch_us(fn) -> float:
        flush.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        return ev0.elapsed_time(ev1) * 1e3

    cases = [
        ("post_pre", 4, 1, 4096),
        ("post_pre", 4, 4, 4096),
        ("post_pre", 4, 5, 4096),
        ("post_pre", 4, 1, 2560),
        ("post_pre", 4, 1, 1536),
        ("pre", 1, 1, 4096),
    ]
    timings = []
    for mode, world, bands, total in cases:
        x, residual, post, comb, pre, fn = make_inputs(mode, world, bands, total, seed=77)
        out0 = torch.zeros_like(residual)
        out3 = torch.zeros_like(residual)
        views0 = (
            torch.zeros((512, SPLITS, MIXES), device=DEVICE),
            torch.zeros((512, SPLITS), device=DEVICE),
            torch.zeros((512, HIDDEN), dtype=torch.bfloat16, device=DEVICE),
            torch.zeros((512, SPLITS), device=DEVICE),
        )
        views3 = tuple(torch.zeros_like(v) for v in views0)
        tail = (0, 0, bands) if bands > 1 else (0,)
        k0 = mhc_module.project_streams_chunk(
            HIDDEN, world=world, bands=bands, mode=mode, read_ahead=0
        )
        k3 = mhc_module.project_streams_chunk(
            HIDDEN,
            world=world,
            bands=bands,
            mode=mode,
            read_ahead=mhc_module._PREFILL_READ_AHEAD_TILES,
        )

        def run0():
            k0(x, residual, post, comb, pre, fn, out0, *views0, *tail)

        def run3():
            k3(x, residual, post, comb, pre, fn, out3, *views3, *tail)

        for _ in range(8):
            run0()
            run3()
        torch.cuda.synchronize()
        assert torch.equal(out0, out3), f"bit mismatch on {mode} bands={bands} total={total}"
        for a, b in zip(views0, views3, strict=True):
            assert torch.equal(a, b), f"view bit mismatch on {mode} bands={bands} total={total}"

        t0_list, t3_list = [], []
        for i in range(40):
            if i % 2 == 0:
                t0_list.append(launch_us(run0))
                t3_list.append(launch_us(run3))
            else:
                t3_list.append(launch_us(run3))
                t0_list.append(launch_us(run0))

        med0 = statistics.median(t0_list)
        med3 = statistics.median(t3_list)
        mean0 = statistics.fmean(t0_list)
        mean3 = statistics.fmean(t3_list)
        paired_diffs = [a - b for a, b in zip(t0_list, t3_list, strict=True)]
        row = {
            "mode": mode,
            "world": world,
            "bands": bands,
            "total_rows": total,
            "launch_rows": 512,
            "plain_median_us": round(med0, 2),
            "ahead_median_us": round(med3, 2),
            "saved_median_us": round(med0 - med3, 2),
            "paired_diff_median_us": round(statistics.median(paired_diffs), 2),
            "plain_mean_us": round(mean0, 2),
            "ahead_mean_us": round(mean3, 2),
            "saved_mean_us": round(mean0 - mean3, 2),
            "passes_10us_gate": (med0 - med3) >= 10.0,
        }
        print("MHC_TIMING_512 " + json.dumps(row, sort_keys=True), flush=True)
        timings.append(row)
    return timings


def main() -> int:
    torch.cuda.set_device(0)
    regs = compile_and_check_registers()
    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "/opt/spark-ds41f/candidate/spark_ds41/tests/kernels/test_deepseek_v41_tilelang_mhc.py",
    ]
    rc = subprocess.run(pytest_cmd).returncode
    if rc != 0:
        return rc
    timings = time_512_row_launches()
    summary = {
        "registers_checked": len(regs),
        "spills": 0,
        "bit_exact": True,
        "max_saved_median_us": max(r["saved_median_us"] for r in timings),
        "any_passes_10us_gate": any(r["passes_10us_gate"] for r in timings),
        "primary_post_pre_b1_4096_saved_median_us": timings[0]["saved_median_us"],
    }
    print("MHC_PROBE_SUMMARY " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    with torch.inference_mode():
        raise SystemExit(main())
