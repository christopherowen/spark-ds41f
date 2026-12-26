# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for Engram decode row caching, cache-size env
parsing, #1505 RoCE collective byte limits, and Engram reader stats export."""

from __future__ import annotations

import ast
import ctypes
import importlib
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGRAM_DIR = REPO_ROOT / "packages/spark_ds41/spark_ds41/engram_rows"
ENGRAM_PY = REPO_ROOT / "packages/spark_ds41/spark_ds41/model/engram.py"
MODEL_PY = REPO_ROOT / "packages/spark_ds41/spark_ds41/model/model.py"
MODEL_STATE_PY = REPO_ROOT / "packages/spark_ds41/spark_ds41/model/model_state.py"
NATIVE_PY = ENGRAM_DIR / "_native.py"
READER_C = ENGRAM_DIR / "_reader.c"
ROWS_PY = ENGRAM_DIR / "rows.py"

NINE_STAT_KEYS = (
    "cache_hits",
    "cache_misses",
    "read_calls",
    "unique_blocks",
    "read_bytes",
    "ids_wait_seconds",
    "read_seconds",
    "consumed_wait_seconds",
    "early_read_seconds",
)

_C_HARNESS = r"""
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PY_SSIZE_T_MAX
#define PY_SSIZE_T_MAX SSIZE_MAX
#endif
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED 0
#endif
static inline int test_posix_fadvise(int fd, off_t off, off_t len, int adv) {
    (void)fd; (void)off; (void)len; (void)adv;
    return 0;
}
#define posix_fadvise test_posix_fadvise

typedef struct {
    char message[512];
} failure_t;

static void system_error(failure_t *failure, const char *operation) {
    snprintf(failure->message, sizeof(failure->message), "%s: %s", operation, strerror(errno));
}

#include "_row_plan.h"

size_t test_ple_plan_sizeof(void) { return sizeof(ple_plan_t); }
unsigned test_ple_cache_max_tokens(void) { return PLE_CACHE_MAX_TOKENS; }
unsigned test_ple_step_dedup_slots(void) { return PLE_STEP_DEDUP_SLOTS; }

ple_plan_t *test_ple_create(int64_t table_rows, uint32_t columns, int64_t max_lookups,
                            int64_t cache_rows) {
    ple_plan_t *p = (ple_plan_t *)calloc(1, sizeof(ple_plan_t));
    if (!p) return NULL;
    int err = ple_plan_init(p, table_rows, table_rows, 0, table_rows, columns,
                            256, 8, max_lookups, cache_rows);
    if (err != 0) {
        free(p);
        return NULL;
    }
    return p;
}

void test_ple_destroy(ple_plan_t *p) {
    if (!p) return;
    ple_plan_release(p);
    free(p);
}

int test_ple_add_sources(ple_plan_t *p, const char *w_path, const char *s_path) {
    int e1 = ple_add_source(p, 0, w_path, 0, false, NULL, NULL);
    if (e1) return e1;
    return ple_add_source(p, 0, s_path, 0, true, NULL, NULL);
}

void test_ple_seed_set(ple_plan_t *p, int64_t id_in_set, int64_t base_id, uint8_t usage_val) {
    size_t set_idx = ple_cache_set_index(id_in_set, p->cache_set_mask);
    for (unsigned w = 0; w < PLE_CACHE_WAYS; w++) {
        p->cache_tags[set_idx][w] = base_id + (int64_t)w;
        p->cache_usage[set_idx][w] = usage_val;
    }
    p->cache_populated += PLE_CACHE_WAYS;
}

int test_ple_plan_and_read(ple_plan_t *p, const int64_t *ids, size_t count,
                           char *dst_w, char *dst_s, int explicit_is_prefill) {
    (void)explicit_is_prefill;
#ifdef HAS_EXPLICIT_IS_PREFILL
    if (explicit_is_prefill >= 0) {
        p->has_explicit_is_prefill = true;
        p->explicit_is_prefill = explicit_is_prefill > 0;
    } else {
        p->has_explicit_is_prefill = false;
        p->explicit_is_prefill = false;
    }
#endif
    if (!ple_plan(p, (const char *)ids, count, false, dst_w, dst_s, false)) {
        return -1;
    }
    /* Execute planned fragments synchronously via pread() to simulate disk reads. */
    for (size_t j = 0; j < p->job_count; j++) {
        ple_job_t *job = &p->jobs[j];
        char *buf = (char *)malloc(job->expected);
        if (!buf) return -2;
        ssize_t n = pread(p->files[job->file].fd, buf, job->expected, (off_t)job->offset);
        if (n != (ssize_t)job->expected) {
            free(buf);
            return -3;
        }
        for (size_t fi = job->begin; fi < job->end; fi++) {
            ple_fragment_t *frag = &p->fragments[fi];
            char *dst = (frag->scale
                             ? dst_s + (size_t)frag->lookup * 8u
                             : dst_w + (size_t)frag->lookup * 256u) +
                        frag->in_row;
            memcpy(dst, buf + (frag->offset - job->offset), frag->length);
        }
        job->saved_buffer = buf;
    }
    ple_cache_commit(p);
    for (size_t j = 0; j < p->job_count; j++) {
        /* saved_buffer is cleared by ple_stash_job; re-read not needed, free if untouched */
        free((void *)p->jobs[j].saved_buffer);
        p->jobs[j].saved_buffer = NULL;
    }
    return 0;
}

int test_ple_last_miss_is_prefill(const ple_plan_t *p) { return p->miss_is_prefill ? 1 : 0; }
uint64_t test_ple_cache_hits(const ple_plan_t *p) { return p->cache_hits; }
uint64_t test_ple_cache_misses(const ple_plan_t *p) { return p->cache_misses; }
size_t test_ple_plan_only_miss_count(ple_plan_t *p, const int64_t *ids, size_t count,
                                     char *dst_w, char *dst_s, int explicit_is_prefill) {
    (void)explicit_is_prefill;
#ifdef HAS_EXPLICIT_IS_PREFILL
    if (explicit_is_prefill >= 0) {
        p->has_explicit_is_prefill = true;
        p->explicit_is_prefill = explicit_is_prefill > 0;
    } else {
        p->has_explicit_is_prefill = false;
        p->explicit_is_prefill = false;
    }
#endif
    if (!ple_plan(p, (const char *)ids, count, false, dst_w, dst_s, false)) {
        return SIZE_MAX;
    }
    return p->miss_count;
}
size_t test_ple_last_miss_count(const ple_plan_t *p) {
    /* Return number of misses planned before commit cleared miss_count by re-checking job_count. */
    return p->job_count;
}
"""


def _compile_row_plan_lib(tmp_dir: Path) -> ctypes.CDLL:
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise unittest.SkipTest("C compiler not available")
    src = tmp_dir / "row_plan_harness.c"
    lib_path = tmp_dir / "librow_plan_harness.so"
    header_text = (ENGRAM_DIR / "_row_plan.h").read_text()
    extra_defs = ["-DHAS_EXPLICIT_IS_PREFILL"] if "has_explicit_is_prefill" in header_text else []
    src.write_text(_C_HARNESS)
    cmd = [
        cc,
        "-O2",
        "-std=c99",
        "-D_POSIX_C_SOURCE=200809L",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        *extra_defs,
        f"-I{ENGRAM_DIR}",
        str(src),
        "-o",
        str(lib_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"Failed to compile _row_plan.h harness:\n{proc.stderr}")
    lib = ctypes.CDLL(str(lib_path))
    lib.test_ple_create.argtypes = [ctypes.c_int64, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int64]
    lib.test_ple_create.restype = ctypes.c_void_p
    lib.test_ple_destroy.argtypes = [ctypes.c_void_p]
    lib.test_ple_add_sources.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.test_ple_add_sources.restype = ctypes.c_int
    lib.test_ple_seed_set.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint8]
    lib.test_ple_plan_and_read.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.test_ple_plan_and_read.restype = ctypes.c_int
    lib.test_ple_last_miss_is_prefill.argtypes = [ctypes.c_void_p]
    lib.test_ple_last_miss_is_prefill.restype = ctypes.c_int
    lib.test_ple_cache_hits.argtypes = [ctypes.c_void_p]
    lib.test_ple_cache_hits.restype = ctypes.c_uint64
    lib.test_ple_cache_misses.argtypes = [ctypes.c_void_p]
    lib.test_ple_cache_misses.restype = ctypes.c_uint64
    lib.test_ple_plan_only_miss_count.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.test_ple_plan_only_miss_count.restype = ctypes.c_size_t
    lib.test_ple_step_dedup_slots.restype = ctypes.c_uint
    return lib


def _exec_engram_functions(names: set[str], env: dict[str, str] | None = None, extra_ns: dict | None = None) -> dict:
    source = ENGRAM_PY.read_text()
    tree = ast.parse(source)
    selected = []
    for node in tree.body:
        targets = (
            [t.id for t in node.targets if isinstance(t, ast.Name)]
            if isinstance(node, ast.Assign)
            else [node.target.id]
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
            else [node.name]
            if isinstance(node, ast.FunctionDef)
            else []
        )
        if names.intersection(targets):
            selected.append(node)
    ns: dict = {
        "os": types.SimpleNamespace(environ=dict(env or {})),
        "lru_cache": __import__("functools").lru_cache,
        "suppress": __import__("contextlib").suppress,
        "torch": types.SimpleNamespace(Tensor=object),
        "model_parallel_is_initialized": lambda: True,
        "get_tensor_model_parallel_world_size": lambda: 1,
    }
    if extra_ns:
        ns.update(extra_ns)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ENGRAM_PY), "exec"), ns)
    return ns


class TestEngramDecodeCacheAndStats(unittest.TestCase):
    def test_row_plan_explicit_decode_caches_above_64_tokens_and_matches_bytes(self):
        """C=13..64 multi-stream decode (80..384 tokens) with explicit is_prefill=False
        must populate the cache even when all 4 ways hold warm entries (usage=2),
        and cache hits must return byte-identical weights and scales."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lib = _compile_row_plan_lib(tmp_path)

            table_rows = 4096
            w_bytes = bytearray(table_rows * 256)
            s_bytes = bytearray(table_rows * 8)
            for r in range(table_rows):
                for j in range(256):
                    w_bytes[r * 256 + j] = (r * 17 + j) & 0xFF
                for j in range(8):
                    s_bytes[r * 8 + j] = (r * 7 + j + 110) & 0xFF
            w_path = tmp_path / "weights.bin"
            s_path = tmp_path / "scales.bin"
            w_path.write_bytes(w_bytes)
            s_path.write_bytes(s_bytes)

            # TP4 column subset (6 of 24 columns) and C=16 (96 tokens > 64).
            cols_mask = sum(1 << c for c in range(0, 24, 4))
            tokens = 96
            total_lookups = tokens * 24
            owned_lookups = tokens * 6

            plan = lib.test_ple_create(table_rows, cols_mask, total_lookups, 256)
            assert plan
            try:
                assert lib.test_ple_add_sources(plan, str(w_path).encode(), str(s_path).encode()) == 0
                # Build 96-token decode lookups; ensure target row 42's set is already full with usage=2.
                ids = (ctypes.c_int64 * total_lookups)()
                for i in range(total_lookups):
                    ids[i] = (i // 24) * 4 + (i % 24)
                target_id = int(ids[0])  # owned col 0
                lib.test_ple_seed_set(plan, target_id, 3000, 2)

                dst_w1 = (ctypes.c_char * (owned_lookups * 256))()
                dst_s1 = (ctypes.c_char * (owned_lookups * 8))()
                assert lib.test_ple_plan_and_read(plan, ids, total_lookups, dst_w1, dst_s1, 0) == 0
                assert lib.test_ple_last_miss_is_prefill(plan) == 0

                # Second decode step with the same IDs must hit cache (including row 0 in the seeded set)
                # and return byte-identical weights and scales.
                hits_before = lib.test_ple_cache_hits(plan)
                misses_before = lib.test_ple_cache_misses(plan)
                dst_w2 = (ctypes.c_char * (owned_lookups * 256))()
                dst_s2 = (ctypes.c_char * (owned_lookups * 8))()
                assert lib.test_ple_plan_and_read(plan, ids, total_lookups, dst_w2, dst_s2, 0) == 0
                hits_delta = lib.test_ple_cache_hits(plan) - hits_before
                misses_delta = lib.test_ple_cache_misses(plan) - misses_before
                assert hits_delta == owned_lookups
                assert misses_delta == 0
                assert bytes(dst_w2) == bytes(dst_w1)
                assert bytes(dst_s2) == bytes(dst_s1)
                assert lib.test_ple_step_dedup_slots() >= 256

                # Explicit prefill (1) must still preserve prefill eviction resistance.
                prefill_ids = (ctypes.c_int64 * 24)(*([100] * 24))
                lib.test_ple_seed_set(plan, 100, 3500, 2)
                hits_pre = lib.test_ple_cache_hits(plan)
                assert lib.test_ple_plan_and_read(plan, prefill_ids, 24, dst_w1, dst_s1, 1) == 0
                assert lib.test_ple_last_miss_is_prefill(plan) == 1
                assert lib.test_ple_plan_and_read(plan, prefill_ids, 24, dst_w2, dst_s2, 1) == 0
                assert lib.test_ple_cache_hits(plan) == hits_pre
            finally:
                lib.test_ple_destroy(plan)


    def test_engram_row_cache_rows_262144_is_not_overloaded_as_auto(self):
        """Explicitly setting SPARK_DS41F_ENGRAM_CACHE_ROWS=262144 must pin 262,144 rows
        rather than triggering _auto_row_cache_rows() (4M / 2.13 GiB trap)."""
        names = {
            "_DEFAULT_ROW_CACHE_ROWS",
            "_parse_row_cache_rows",
            "ENGRAM_ROW_CACHE_ROWS",
            "_engram_row_cache_rows",
        }
        ns_explicit = _exec_engram_functions(
            names,
            env={"SPARK_DS41F_ENGRAM_CACHE_ROWS": "262144"},
            extra_ns={"_auto_row_cache_rows": lambda: 4_194_304},
        )
        assert ns_explicit["_engram_row_cache_rows"]() == 262_144

        ns_unset = _exec_engram_functions(
            names,
            env={},
            extra_ns={"_auto_row_cache_rows": lambda: 4_194_304},
        )
        assert ns_unset["_engram_row_cache_rows"]() == 4_194_304

        ns_auto = _exec_engram_functions(
            names,
            env={"SPARK_DS41F_ENGRAM_CACHE_ROWS": "auto"},
            extra_ns={"_auto_row_cache_rows": lambda: 2_097_152},
        )
        assert ns_auto["_engram_row_cache_rows"]() == 2_097_152


    def test_roce_all_gather_chunk_rows_respects_collective_bytes_limit_1505(self):
        """Issue #1505: _roce_all_gather_chunk_rows must cap slices by both per-rank
        all_gather_max_bytes (4 MiB) and SPARKNET_ROCE_MAX_COLLECTIVE_BYTES (16 MiB)."""
        shard_cap = 4 * 1024 * 1024
        collective_cap = 16 * 1024 * 1024

        for tp_size, cols, expected_step in (
            (4, 6400, 204),
            (5, 5120, 204),
            (6, 4288, 204),
            (7, 3680, 204),
            (8, 3200, 204),
        ):
            roce_comm = types.SimpleNamespace(
                disabled=False,
                world_size=tp_size,
                all_gather_max_bytes=shard_cap,
                _max_collective_bytes=lambda cap=collective_cap: cap,
                should_all_gather=lambda t, dim, ws=tp_size: (
                    t.numel() * t.element_size() <= shard_cap
                    and ws * t.numel() * t.element_size() <= collective_cap
                ),
            )
            fake_dist = types.ModuleType("vllm.distributed")
            fake_dist.get_tp_group = lambda rc=roce_comm, ws=tp_size: types.SimpleNamespace(
                world_size=ws,
                device_communicator=types.SimpleNamespace(roce_ar_comm=rc),
            )
            saved_vllm = sys.modules.get("vllm")
            saved_dist = sys.modules.get("vllm.distributed")
            fake_vllm = types.ModuleType("vllm")
            fake_vllm.distributed = fake_dist
            sys.modules["vllm"] = fake_vllm
            sys.modules["vllm.distributed"] = fake_dist
            try:
                ns = _exec_engram_functions(
                    {"_roce_all_gather_chunk_rows"},
                    extra_ns={"get_tensor_model_parallel_world_size": lambda ws=tp_size: ws},
                )
                fn = ns["_roce_all_gather_chunk_rows"]
                tensor = types.SimpleNamespace(
                    shape=(408, cols),
                    numel=lambda c=cols: 408 * c,
                    element_size=lambda: 2,
                )
                step = fn(tensor, 0)
                assert step == expected_step, f"TP{tp_size} cols={cols}: got {step}, expected {expected_step}"
                assert tp_size * step * cols * 2 <= collective_cap
                assert step * cols * 2 <= shard_cap
            finally:
                if saved_vllm is None:
                    sys.modules.pop("vllm", None)
                else:
                    sys.modules["vllm"] = saved_vllm
                if saved_dist is None:
                    sys.modules.pop("vllm.distributed", None)
                else:
                    sys.modules["vllm.distributed"] = saved_dist


    def test_engram_reader_9_stats_export_read_only_and_closed_readers(self):
        """All 9 _reader.c stats must be exported off-hot-path, read-only via cache_stats()
        and collect_disk_engram_stats(), safely skipping closed readers with zero hot-path
        side effects in prepare_inputs()."""
        rows_src = ROWS_PY.read_text()
        rows_tree = ast.parse(rows_src)
        stat_keys_node = next(
            n
            for n in rows_tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            and (
                (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ENGRAM_READER_STAT_KEYS" for t in n.targets))
                or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "ENGRAM_READER_STAT_KEYS")
            )
        )
        rows_cls = next(n for n in rows_tree.body if isinstance(n, ast.ClassDef) and n.name == "EngramDiskRows")
        rows_methods = {n.name: n for n in rows_cls.body if isinstance(n, ast.FunctionDef)}
        assert "cache_stats" in rows_methods

        rows_ns: dict = {"dict": dict, "int": int, "float": float, "RuntimeError": RuntimeError}
        exec(
            compile(
                ast.Module(body=[stat_keys_node, rows_methods["stats"], rows_methods["cache_stats"]], type_ignores=[]),
                str(ROWS_PY),
                "exec",
            ),
            rows_ns,
        )
        assert tuple(rows_ns["ENGRAM_READER_STAT_KEYS"]) == NINE_STAT_KEYS

        fake_raw = {
            "failure": None,
            "steps": 12,
            "lookups": 576,
            "queued": 0,
            "cache_hits": 450,
            "cache_misses": 126,
            "read_calls": 98,
            "unique_blocks": 90,
            "read_bytes": 368640,
            "ids_wait_seconds": 0.012,
            "read_seconds": 0.034,
            "consumed_wait_seconds": 0.002,
            "early_read_seconds": 0.005,
        }

        def make_disk_rows(raw_dict, *, closed=False, reader_obj=object()):
            obj = types.SimpleNamespace(
                _closed=closed,
                _reader=reader_obj,
                cache_rows=2_097_152,
                native=types.SimpleNamespace(status=lambda r: dict(raw_dict)),
            )
            obj.stats = types.MethodType(rows_ns["stats"], obj)
            obj.cache_stats = types.MethodType(rows_ns["cache_stats"], obj)
            return obj

        active_rows = make_disk_rows(fake_raw)
        cs = active_rows.cache_stats()
        for key in NINE_STAT_KEYS:
            assert cs[key] == fake_raw[key]
        assert abs(cs["cache_hit_rate"] - (450 / 576)) < 1e-9
        assert cs["steps"] == 12 and cs["lookups"] == 576 and cs["cache_rows"] == 2_097_152

        zero_rows = make_disk_rows({**fake_raw, "cache_hits": 0, "cache_misses": 0})
        assert zero_rows.cache_stats()["cache_hit_rate"] == 0.0

        closed_rows_flag = make_disk_rows(fake_raw, closed=True)
        closed_rows_none = make_disk_rows(fake_raw, closed=False, reader_obj=None)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            closed_rows_flag.cache_stats()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            closed_rows_none.cache_stats()

        engram_src = ENGRAM_PY.read_text()
        assert "prometheus_client" not in engram_src
        engram_tree = ast.parse(engram_src)
        wanted_defs = {"collect_disk_engram_stats", "format_disk_engram_stats"}
        found_defs = {n.name for n in engram_tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted_defs}
        assert found_defs == wanted_defs

        ns_engram = _exec_engram_functions(
            wanted_defs | {"ENGRAM_READER_STAT_KEYS"},
            extra_ns={"ENGRAM_READER_STAT_KEYS": NINE_STAT_KEYS, "Any": object, "Sequence": list},
        )

        def make_engram(layer_id, disk_rows):
            return types.SimpleNamespace(
                layer_hash_index=0 if layer_id == 1 else 1,
                embed_tokens=types.SimpleNamespace(
                    caps=types.SimpleNamespace(layer_id=layer_id, tp_rank=0),
                    disk_rows=disk_rows,
                ),
            )

        fake_model = types.SimpleNamespace(
            modules=lambda: [
                make_engram(1, active_rows),
                make_engram(1, active_rows),  # duplicate pointer should be deduplicated
                make_engram(14, closed_rows_flag),
                make_engram(14, closed_rows_none),
            ]
        )
        entries = ns_engram["collect_disk_engram_stats"]([fake_model])
        assert len(entries) == 1
        entry = entries[0]
        assert entry["layer_id"] == 1
        for key in NINE_STAT_KEYS:
            assert entry[key] == fake_raw[key]
        assert abs(entry["cache_hit_rate"] - (450 / 576)) < 1e-9
        summary = ns_engram["format_disk_engram_stats"](entries)
        assert "cache_hits=450" in summary and "read_bytes=368640" in summary

        ms_src = MODEL_STATE_PY.read_text()
        assert "prometheus_client" not in ms_src
        assert "maybe_log_disk_engram_stats" not in ms_src
        ms_tree = ast.parse(ms_src)
        ms_cls = next(n for n in ms_tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41ModelState")
        ms_methods = {n.name: n for n in ms_cls.body if isinstance(n, ast.FunctionDef)}
        assert "disk_engram_stats" in ms_methods

        ms_ns = {
            "Any": object,
            "collect_disk_engram_stats": ns_engram["collect_disk_engram_stats"],
        }
        exec(compile(ast.Module(body=[ms_methods["disk_engram_stats"]], type_ignores=[]), str(MODEL_STATE_PY), "exec"), ms_ns)
        state_obj = types.SimpleNamespace(disk_engram_models=(fake_model,))
        state_obj.disk_engram_stats = types.MethodType(ms_ns["disk_engram_stats"], state_obj)
        got = state_obj.disk_engram_stats()
        assert len(got) == 1 and got[0]["cache_hits"] == 450


    def test_is_prefill_glue_passthrough_chain_pure_decode_mixed_and_missing(self):
        """Verify full Python glue chain:
        model_state.prepare_inputs -> model.prepare_disk_engram -> Engram.stage_rows
        -> ParallelEngramEmbedding.stage_rows -> EngramDiskRows.stage -> native.submit,
        covering pure decode (has_prefill=False -> 0), mixed prefill+decode (has_prefill=True -> 1),
        missing has_prefill (None -> 6-arg legacy fallback), and deferred segmented staging."""
        rows_tree = ast.parse(ROWS_PY.read_text())
        rows_cls = next(n for n in rows_tree.body if isinstance(n, ast.ClassDef) and n.name == "EngramDiskRows")
        rows_stage_node = next(n for n in rows_cls.body if isinstance(n, ast.FunctionDef) and n.name == "stage")

        engram_tree = ast.parse(ENGRAM_PY.read_text())
        emb_cls = next(n for n in engram_tree.body if isinstance(n, ast.ClassDef) and n.name == "ParallelEngramEmbedding")
        eng_cls = next(n for n in engram_tree.body if isinstance(n, ast.ClassDef) and n.name == "Engram")
        emb_stage_node = next(n for n in emb_cls.body if isinstance(n, ast.FunctionDef) and n.name == "stage_rows")
        eng_stage_node = next(n for n in eng_cls.body if isinstance(n, ast.FunctionDef) and n.name == "stage_rows")
        eng_inv_node = next(n for n in eng_cls.body if isinstance(n, ast.FunctionDef) and n.name == "invalidate_disk_output")

        model_tree = ast.parse(MODEL_PY.read_text())
        local_eng_fn = next(n for n in model_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_local_engrams_with_layer_idx")
        extract_fn = next(n for n in model_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_extract_early_for_layer")
        m_cls = next(n for n in model_tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Model")
        m_methods = {n.name: n for n in m_cls.body if isinstance(n, ast.FunctionDef)}

        ms_tree = ast.parse(MODEL_STATE_PY.read_text())
        ms_cls = next(n for n in ms_tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41ModelState")
        ms_prepare_node = next(n for n in ms_cls.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_inputs")

        submit_calls: list[tuple] = []
        fake_cuda = types.SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            is_initialized=lambda: True,
            current_stream=lambda dev=None: types.SimpleNamespace(cuda_stream=123),
            stream=lambda s: __import__("contextlib").nullcontext(),
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda, Tensor=object)
        fake_driver = types.SimpleNamespace(cuStreamWriteValue32=lambda *args: (0,))
        fake_cuda_bindings = types.ModuleType("cuda.bindings")
        fake_cuda_bindings.driver = fake_driver
        fake_cuda_pkg = types.ModuleType("cuda")
        fake_cuda_pkg.bindings = fake_cuda_bindings
        fake_lookback = types.ModuleType("spark_ds41.tilelang.lookback")
        fake_lookback.gather_lookback = lambda *args: None
        fake_tl = types.ModuleType("spark_ds41.tilelang")
        fake_tl.lookback = fake_lookback
        fake_sp_pkg = types.ModuleType("spark_ds41")
        fake_sp_pkg.tilelang = fake_tl
        fake_sp_engram_rows = types.ModuleType("spark_ds41.engram_rows")
        fake_sp_host_hash = types.ModuleType("spark_ds41.engram_rows.host_hash")
        fake_sp_host_hash.UNKNOWN = -2**63

        saved_mods = {
            k: sys.modules.get(k)
            for k in (
                "cuda",
                "cuda.bindings",
                "spark_ds41",
                "spark_ds41.tilelang",
                "spark_ds41.tilelang.lookback",
                "spark_ds41.engram_rows",
                "spark_ds41.engram_rows.host_hash",
            )
        }
        sys.modules["cuda"] = fake_cuda_pkg
        sys.modules["cuda.bindings"] = fake_cuda_bindings
        sys.modules["spark_ds41"] = fake_sp_pkg
        sys.modules["spark_ds41.tilelang"] = fake_tl
        sys.modules["spark_ds41.tilelang.lookback"] = fake_lookback
        sys.modules["spark_ds41.engram_rows"] = fake_sp_engram_rows
        sys.modules["spark_ds41.engram_rows.host_hash"] = fake_sp_host_hash

        try:
            glue_ns: dict = {
                "torch": fake_torch,
                "np": types.SimpleNamespace(
                    ndarray=object,
                    int64=int,
                    ascontiguousarray=lambda x, dtype=None: x,
                ),
                "typing": __import__("typing"),
                "Any": object,
                "islice": __import__("itertools").islice,
                "host_hash": fake_sp_host_hash,
                "_check": lambda res, op: None,
            }
            exec(
                compile(
                    ast.Module(
                        body=[
                            rows_stage_node,
                            emb_stage_node,
                            eng_inv_node,
                            eng_stage_node,
                            local_eng_fn,
                            extract_fn,
                            m_methods["_stage_engram_rows"],
                            m_methods["prepare_disk_engram"],
                        ],
                        type_ignores=[],
                    ),
                    "engram_glue",
                    "exec",
                ),
                glue_ns,
            )

            class _FakeSuperBase:
                def prepare_inputs(self, input_batch, req_states):
                    return {}

            state_cls_mod = ast.fix_missing_locations(
                ast.Module(
                    body=[
                        ast.ClassDef(
                            name="TestState",
                            bases=[ast.Name(id="_FakeSuperBase", ctx=ast.Load())],
                            keywords=[],
                            body=[ms_prepare_node],
                            decorator_list=[],
                        )
                    ],
                    type_ignores=[],
                )
            )
            state_scope = {**glue_ns, "_FakeSuperBase": _FakeSuperBase}
            exec(compile(state_cls_mod, str(MODEL_STATE_PY), "exec"), state_scope)
            TestState = state_scope["TestState"]

            class _FakeTensor:
                def __init__(self, shape):
                    self.shape = shape
                    self.is_cuda = True
                    self.device = "cuda"

                def view(self, *args):
                    return self

                def numel(self):
                    n = 1
                    for d in self.shape:
                        n *= d
                    return n

                def __getitem__(self, item):
                    return self

                def copy_(self, src, non_blocking=False):
                    return self

            class _FakeDiskRows:
                def __init__(self):
                    self.max_lookups = 4096 * 24
                    self.check_early = False
                    self._reader = object()
                    self._sequence = 0
                    self._ids_seq_device = 0x1000
                    self.ids = _FakeTensor((self.max_lookups,))
                    self.native = types.SimpleNamespace(
                        CTRL_IDS_SEQ=0,
                        has_unknown=lambda arr: False,
                        submit=lambda *args: submit_calls.append(args),
                    )

                def raise_if_failed(self):
                    return None

            _FakeDiskRows.stage = glue_ns["stage"]

            emb_ns: dict = {"torch": fake_torch}
            eng_ns: dict = {"torch": fake_torch}
            exec(compile(ast.Module(body=[emb_stage_node], type_ignores=[]), str(ENGRAM_PY), "exec"), emb_ns)
            exec(compile(ast.Module(body=[eng_inv_node, eng_stage_node], type_ignores=[]), str(ENGRAM_PY), "exec"), eng_ns)

            def build_model():
                engs = []
                for h_idx in (0, 1):
                    emb = types.SimpleNamespace(hashes=_FakeTensor((4096, 24)), disk_rows=_FakeDiskRows())
                    emb.stage_rows = types.MethodType(emb_ns["stage_rows"], emb)
                    eng = types.SimpleNamespace(
                        layer_hash_index=h_idx,
                        _supports_is_prefill=True,
                        embed_tokens=emb,
                        staged_rows=types.SimpleNamespace(zero_=lambda: None),
                        _disk_prepared=False,
                        _disk_prepared_tokens=0,
                    )
                    eng.invalidate_disk_output = types.MethodType(eng_ns["invalidate_disk_output"], eng)
                    eng.stage_rows = types.MethodType(eng_ns["stage_rows"], eng)
                    engs.append(eng)
                layers = [types.SimpleNamespace(engram=engs[0]), types.SimpleNamespace(engram=engs[1])]
                model = types.SimpleNamespace(
                    start_layer=0,
                    end_layer=2,
                    layers=layers,
                    prepared_engram_hashes=_FakeTensor((4096, 2, 24)),
                    engram_hash=types.SimpleNamespace(run_native=lambda *args: None),
                )
                model._stage_engram_rows = glue_ns["_stage_engram_rows"]
                model.prepare_disk_engram = types.MethodType(glue_ns["prepare_disk_engram"], model)
                return model

            model = build_model()
            state = TestState.__new__(TestState)
            state.lookback_token_ids = _FakeTensor((16, 3))
            state.disk_engram_models = (model,)
            state.ced_state = None
            state.steering = None
            state.lite_moe = None
            state.lora_runtime = None
            state._early_engram_ids = lambda m, ib, active_layers=None: None
            state._segment_has_post_engram_window = lambda m, seg, fin: True
            state._make_engram_prefetch = lambda m, ib: None
            req_states = types.SimpleNamespace(
                num_computed_tokens=types.SimpleNamespace(gpu=None),
                all_token_ids=types.SimpleNamespace(gpu=None),
            )

            # 1) Pure multi-stream decode (96 tokens, has_prefill=False): must pass 7th arg = 0.
            submit_calls.clear()
            batch_decode = types.SimpleNamespace(
                input_ids=_FakeTensor((96,)),
                query_start_loc=_FakeTensor((17,)),
                idx_mapping=_FakeTensor((16,)),
                has_prefill=False,
            )
            state.prepare_inputs(batch_decode, req_states)
            assert len(submit_calls) == 2
            assert all(len(c) == 7 and c[6] == 0 for c in submit_calls), submit_calls

            # 2) Mixed prefill+decode (has_prefill=True): must pass 7th arg = 1 (including deferred L14 closure).
            submit_calls.clear()
            batch_mixed = types.SimpleNamespace(
                input_ids=_FakeTensor((96,)),
                query_start_loc=_FakeTensor((17,)),
                idx_mapping=_FakeTensor((16,)),
                has_prefill=True,
            )
            class _FakeEarlyArr:
                def __init__(self, n: int):
                    self.dtype = int
                    self.flags = types.SimpleNamespace(c_contiguous=True)
                    self.shape = (n,)

                def reshape(self, *args):
                    return self

                def __eq__(self, other):
                    return types.SimpleNamespace(any=lambda: False)

            state._early_engram_ids = lambda m, ib, active_layers=None: (
                _FakeEarlyArr(96 * 24),
                lambda: _FakeEarlyArr(96 * 24),
            )
            state.prepare_inputs(batch_mixed, req_states)
            assert len(submit_calls) == 1
            assert len(submit_calls[0]) == 7 and submit_calls[0][6] == 1
            assert callable(model._pending_engram_stage)
            model._pending_engram_stage()
            assert len(submit_calls) == 2
            assert len(submit_calls[1]) == 7 and submit_calls[1][6] == 1

            # 3) Missing has_prefill attribute (None): fail-safe fallback passes 6 args (no 7th arg).
            submit_calls.clear()
            state._early_engram_ids = lambda m, ib, active_layers=None: None
            batch_missing = types.SimpleNamespace(
                input_ids=_FakeTensor((96,)),
                query_start_loc=_FakeTensor((17,)),
                idx_mapping=_FakeTensor((16,)),
            )
            state.prepare_inputs(batch_missing, req_states)
            assert len(submit_calls) == 2
            assert all(len(c) == 6 for c in submit_calls), submit_calls
        finally:
            for k, prev in saved_mods.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


    def test_roce_non_positive_and_boolean_collective_bytes_1505(self):
        """Non-positive (-1, 0) or boolean max_collective_bytes must NOT trigger early break
        and must fall back cleanly to _max_collective_bytes() / env."""
        shard_cap = 4 * 1024 * 1024
        collective_cap = 16 * 1024 * 1024
        saved_vllm = sys.modules.get("vllm")
        saved_dist = sys.modules.get("vllm.distributed")
        try:
            for bad_val in (-1, 0, True):
                roce_comm = types.SimpleNamespace(
                    disabled=False,
                    world_size=8,
                    all_gather_max_bytes=shard_cap,
                    max_collective_bytes=bad_val,
                    _max_collective_bytes=lambda: collective_cap,
                    should_all_gather=lambda t, dim: False,
                )
                fake_dist = types.ModuleType("vllm.distributed")
                fake_dist.get_tp_group = lambda rc=roce_comm: types.SimpleNamespace(
                    world_size=8,
                    device_communicator=types.SimpleNamespace(roce_ar_comm=rc),
                )
                fake_vllm = types.ModuleType("vllm")
                fake_vllm.distributed = fake_dist
                sys.modules["vllm"] = fake_vllm
                sys.modules["vllm.distributed"] = fake_dist
                ns = _exec_engram_functions(
                    {"_roce_all_gather_chunk_rows"},
                    extra_ns={"get_tensor_model_parallel_world_size": lambda: 8},
                )
                tensor = types.SimpleNamespace(shape=(408, 3200), numel=lambda: 408 * 3200, element_size=lambda: 2)
                assert ns["_roce_all_gather_chunk_rows"](tensor, 0) == 204, f"failed for max_collective_bytes={bad_val!r}"

            # Non-positive env var must be ignored safely rather than capping to 1 row.
            roce_comm_no_attr = types.SimpleNamespace(
                disabled=False,
                world_size=4,
                all_gather_max_bytes=shard_cap,
                should_all_gather=lambda t, dim: False,
            )
            fake_dist = types.ModuleType("vllm.distributed")
            fake_dist.get_tp_group = lambda: types.SimpleNamespace(
                world_size=4,
                device_communicator=types.SimpleNamespace(roce_ar_comm=roce_comm_no_attr),
            )
            fake_vllm = types.ModuleType("vllm")
            fake_vllm.distributed = fake_dist
            sys.modules["vllm"] = fake_vllm
            sys.modules["vllm.distributed"] = fake_dist
            ns_env = _exec_engram_functions(
                {"_roce_all_gather_chunk_rows"},
                env={"SPARKNET_ROCE_MAX_COLLECTIVE_BYTES": "-1"},
                extra_ns={"get_tensor_model_parallel_world_size": lambda: 4},
            )
            tensor_tp4 = types.SimpleNamespace(shape=(408, 6400), numel=lambda: 408 * 6400, element_size=lambda: 2)
            assert ns_env["_roce_all_gather_chunk_rows"](tensor_tp4, 0) == 204
        finally:
            if saved_vllm is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = saved_vllm
            if saved_dist is None:
                sys.modules.pop("vllm.distributed", None)
            else:
                sys.modules["vllm.distributed"] = saved_dist


    def test_engram_native_abi_version_9_and_mismatch_error(self):
        """ABI_VERSION in _native.py and _reader.c must both be 9, and _native.load()
        must fail clearly when loading a stale ABI-8 shared library."""
        native_src = NATIVE_PY.read_text()
        reader_src = READER_C.read_text()
        assert "#define ABI_VERSION 9" in reader_src
        assert "ABI_VERSION = 9" in native_src

        spec = importlib.util.spec_from_file_location("test_engram_native_mod", NATIVE_PY)
        native_mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(native_mod)
        assert native_mod.ABI_VERSION == 9

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stale_abi8 = tmp_path / "stale_reader_abi8.py"
            valid_abi9 = tmp_path / "valid_reader_abi9.py"
            stale_abi8.write_text("ABI_VERSION = 8\n")
            valid_abi9.write_text("ABI_VERSION = 9\n")
            importlib.invalidate_caches()
            native_mod.load.cache_clear()
            orig_build = native_mod._build
            try:
                native_mod._build = lambda *args, **kwargs: stale_abi8
                with self.assertRaisesRegex(RuntimeError, "ABI does not match"):
                    native_mod.load()
                importlib.invalidate_caches()
                native_mod._build = lambda *args, **kwargs: valid_abi9
                native_mod.load.cache_clear()
                loaded = native_mod.load()
                assert loaded.ABI_VERSION == 9
            finally:
                native_mod._build = orig_build
                native_mod.load.cache_clear()


    def test_row_plan_0ulp_equivalence_boundaries_and_dedup_slots(self):
        """Verify 0-ULP byte equivalence vs uncached reads across C=13..64 (80/192/384 tokens),
        legacy fallback when is_prefill=-1, and reduced collisions with 512 dedup slots."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lib = _compile_row_plan_lib(tmp_path)
            assert lib.test_ple_step_dedup_slots() == 512

            table_rows = 4096
            w_bytes = bytes((r * 29 + j) & 0xFF for r in range(table_rows) for j in range(256))
            s_bytes = bytes((r * 13 + j + 100) & 0xFF for r in range(table_rows) for j in range(8))
            w_path = tmp_path / "w.bin"
            s_path = tmp_path / "s.bin"
            w_path.write_bytes(w_bytes)
            s_path.write_bytes(s_bytes)

            cols_mask = sum(1 << c for c in range(0, 24, 4))
            for tokens in (80, 192, 384):
                total_lookups = tokens * 24
                owned_lookups = tokens * 6
                uncached = lib.test_ple_create(table_rows, cols_mask, total_lookups, 0)
                cached = lib.test_ple_create(table_rows, cols_mask, total_lookups, 16384)
                assert uncached and cached
                try:
                    assert lib.test_ple_add_sources(uncached, str(w_path).encode(), str(s_path).encode()) == 0
                    assert lib.test_ple_add_sources(cached, str(w_path).encode(), str(s_path).encode()) == 0
                    ids = (ctypes.c_int64 * total_lookups)(
                        *((i // 24) * 7 + (i % 24) for i in range(total_lookups))
                    )
                    ref_w = (ctypes.c_char * (owned_lookups * 256))()
                    ref_s = (ctypes.c_char * (owned_lookups * 8))()
                    hit_w = (ctypes.c_char * (owned_lookups * 256))()
                    hit_s = (ctypes.c_char * (owned_lookups * 8))()
                    assert lib.test_ple_plan_and_read(uncached, ids, total_lookups, ref_w, ref_s, 0) == 0
                    assert lib.test_ple_plan_and_read(cached, ids, total_lookups, hit_w, hit_s, 0) == 0
                    assert lib.test_ple_last_miss_is_prefill(cached) == 0
                    assert bytes(hit_w) == bytes(ref_w)
                    assert bytes(hit_s) == bytes(ref_s)
                    # Second step hits cache and stays byte-identical to uncached read.
                    hit_w2 = (ctypes.c_char * (owned_lookups * 256))()
                    hit_s2 = (ctypes.c_char * (owned_lookups * 8))()
                    assert lib.test_ple_plan_and_read(cached, ids, total_lookups, hit_w2, hit_s2, 0) == 0
                    assert lib.test_ple_cache_hits(cached) >= owned_lookups - 16
                    assert bytes(hit_w2) == bytes(ref_w)
                    assert bytes(hit_s2) == bytes(ref_s)
                    # Legacy omitted is_prefill (-1) preserves >64 token fallback.
                    assert lib.test_ple_plan_and_read(cached, ids, total_lookups, hit_w, hit_s, -1) == 0
                    assert lib.test_ple_last_miss_is_prefill(cached) == 1
                finally:
                    lib.test_ple_destroy(uncached)
                    lib.test_ple_destroy(cached)

            # Dedup check: 120 unique IDs interleaved twice across 240 owned lookups should have
            # far fewer duplicate miss_ids with 512 dedup slots than 64.
            dedup_plan = lib.test_ple_create(table_rows, cols_mask, 40 * 24, 2048)
            assert dedup_plan
            try:
                assert lib.test_ple_add_sources(dedup_plan, str(w_path).encode(), str(s_path).encode()) == 0
                # Build 40 tokens = 240 owned lookups where tokens 20..39 repeat tokens 0..19.
                arr = []
                for t in range(40):
                    base = (t % 20) * 24
                    for c in range(24):
                        arr.append(base + c)
                ids_dup = (ctypes.c_int64 * len(arr))(*arr)
                dw = (ctypes.c_char * (40 * 6 * 256))()
                ds = (ctypes.c_char * (40 * 6 * 8))()
                miss_count = lib.test_ple_plan_only_miss_count(dedup_plan, ids_dup, len(arr), dw, ds, 0)
                # With 120 unique owned IDs and 512 dedup slots, collisions are near zero (vs ~120->160+ at 64).
                assert 120 <= miss_count <= 135
            finally:
                lib.test_ple_destroy(dedup_plan)


    def test_engram_row_cache_env_and_roce_edge_cases(self):
        """Verify boundary/invalid SPARK_DS41F_ENGRAM_CACHE_ROWS and #1505 env fallback."""
        names = {
            "_DEFAULT_ROW_CACHE_ROWS",
            "_parse_row_cache_rows",
            "ENGRAM_ROW_CACHE_ROWS",
            "_engram_row_cache_rows",
        }
        ns = _exec_engram_functions(names, env={"SPARK_DS41F_ENGRAM_CACHE_ROWS": "0"})
        assert ns["_engram_row_cache_rows"]() == 0
        assert ns["_parse_row_cache_rows"]("  ") is None
        assert ns["_parse_row_cache_rows"]("AUTO") is None
        with self.assertRaises(ValueError):
            ns["_parse_row_cache_rows"]("-1")
        with self.assertRaises(ValueError):
            ns["_parse_row_cache_rows"]("not-an-int")

        # #1505 env fallback when roce_comm lacks _max_collective_bytes attribute.
        roce_comm = types.SimpleNamespace(
            disabled=False,
            all_gather_max_bytes=4 * 1024 * 1024,
            should_all_gather=lambda t, dim: False,
        )
        fake_dist = types.ModuleType("vllm.distributed")
        fake_dist.get_tp_group = lambda: types.SimpleNamespace(
            world_size=8,
            device_communicator=types.SimpleNamespace(roce_ar_comm=roce_comm),
        )
        saved_vllm = sys.modules.get("vllm")
        saved_dist = sys.modules.get("vllm.distributed")
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.distributed = fake_dist
        sys.modules["vllm"] = fake_vllm
        sys.modules["vllm.distributed"] = fake_dist
        try:
            ns_roce = _exec_engram_functions(
                {"_roce_all_gather_chunk_rows"},
                env={"SPARKNET_ROCE_MAX_COLLECTIVE_BYTES": str(16 * 1024 * 1024)},
                extra_ns={"get_tensor_model_parallel_world_size": lambda: 8},
            )
            tensor = types.SimpleNamespace(shape=(408, 3200), numel=lambda: 408 * 3200, element_size=lambda: 2)
            assert ns_roce["_roce_all_gather_chunk_rows"](tensor, 0) == 204
        finally:
            if saved_vllm is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = saved_vllm
            if saved_dist is None:
                sys.modules.pop("vllm.distributed", None)
            else:
                sys.modules["vllm.distributed"] = saved_dist


if __name__ == "__main__":
    unittest.main()
