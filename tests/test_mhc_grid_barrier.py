import ast
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MHC_SOURCE = ROOT / "packages/spark_ds41/spark_ds41/tilelang/mhc.py"


def load_fused_norm_header() -> str:
    tree = ast.parse(MHC_SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_MHC_FUSED_NORM_HEADER":
                    value = ast.literal_eval(node.value)
                    assert isinstance(value, str)
                    return value
    raise AssertionError("_MHC_FUSED_NORM_HEADER not found in mhc.py")


def extract_barrier_function(header: str) -> str:
    start = header.index("__device__ __forceinline__ void tl_mhc_grid_barrier_seq(")
    brace_start = header.index("{", start)
    depth = 0
    for idx in range(brace_start, len(header)):
        ch = header[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return header[start : idx + 1]
    raise AssertionError("unterminated tl_mhc_grid_barrier_seq")


def lower_ptx_to_host_cpp(func_src: str) -> str:
    out = func_src
    out = re.sub(
        r'asm\s+volatile\(\s*"atom\.acq_rel\.gpu\.global\.add\.u32\s+%0,\s*\[%1\],\s*1;"\s*:\s*"=r"\(([^)]+)\)\s*:\s*"l"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"\1 = host_atom_add_acq_rel(\2, 1u);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"atom\.acq_rel\.gpu\.global\.inc\.u32\s+%0,\s*\[%1\],\s*%2;"\s*:\s*"=r"\(([^)]+)\)\s*:\s*"l"\(([^)]+)\),\s*"r"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"\1 = host_atom_inc_acq_rel(\2, \3);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"st\.release\.gpu\.global\.u32\s+\[%0\],\s*%1;"\s*::\s*"l"\(([^)]+)\),\s*"r"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"host_st_release(\1, \2);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"st\.relaxed\.gpu\.global\.u32\s+\[%0\],\s*%1;"\s*::\s*"l"\(([^)]+)\),\s*"r"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"host_st_relaxed(\1, \2);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"ld\.acquire\.gpu\.global\.u32\s+%0,\s*\[%1\];"\s*:\s*"=r"\(([^)]+)\)\s*:\s*"l"\(([^)]+)\)\s*:\s*"memory"\s*\);',
        r"\1 = host_ld_acquire(\2);",
        out,
    )
    out = re.sub(
        r'asm\s+volatile\(\s*"nanosleep\.u32\s+[0-9]+;"\s*\);',
        r"host_spin_pause();",
        out,
    )
    return out


HOST_SHIM = r"""
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define __device__
#define __forceinline__ inline

struct Dim3Stub { unsigned x; };
static thread_local Dim3Stub threadIdx{0u};
struct DeadlockAbort {};
static std::atomic<bool> g_timed_out{false};
static std::chrono::steady_clock::time_point g_deadline;

static inline void __syncthreads() {}
static inline void __threadfence() {
  std::atomic_thread_fence(std::memory_order_seq_cst);
}
static inline uint32_t atomicAdd(uint32_t* ptr, uint32_t val) {
  return std::atomic_ref<uint32_t>(*ptr).fetch_add(val, std::memory_order_acq_rel);
}
static inline uint32_t host_atom_add_acq_rel(uint32_t* ptr, uint32_t val) {
  return std::atomic_ref<uint32_t>(*ptr).fetch_add(val, std::memory_order_acq_rel);
}
static inline uint32_t host_atom_inc_acq_rel(uint32_t* ptr, uint32_t limit) {
  std::atomic_ref<uint32_t> ref(*ptr);
  uint32_t old = ref.load(std::memory_order_relaxed);
  for (;;) {
    uint32_t next = (old >= limit) ? 0u : (old + 1u);
    if (ref.compare_exchange_weak(
            old, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return old;
    }
  }
}
static inline void host_st_release(uint32_t* ptr, uint32_t val) {
  std::atomic_ref<uint32_t>(*ptr).store(val, std::memory_order_release);
}
static inline void host_st_relaxed(uint32_t* ptr, uint32_t val) {
  std::atomic_ref<uint32_t>(*ptr).store(val, std::memory_order_relaxed);
}
static inline uint32_t host_ld_acquire(uint32_t* ptr) {
  if (g_timed_out.load(std::memory_order_relaxed) ||
      std::chrono::steady_clock::now() > g_deadline) {
    g_timed_out.store(true, std::memory_order_relaxed);
    throw DeadlockAbort{};
  }
  return std::atomic_ref<uint32_t>(*ptr).load(std::memory_order_acquire);
}
static inline void host_spin_pause() {
  std::this_thread::yield();
}
"""

HOST_DRIVER = r"""
static int run_case(
    uint32_t expected,
    uint32_t init0,
    uint32_t init1,
    uint32_t iters,
    bool require_zero_ctrl0_on_even) {
  uint32_t ctrl[2] = {init0, init1};
  std::vector<uint32_t> scratch(2u * expected, 0u);
  std::atomic<uint32_t> errors{0u};
  g_timed_out.store(false, std::memory_order_relaxed);
  g_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);

  std::vector<std::thread> threads;
  threads.reserve(expected);
  for (uint32_t bx = 0u; bx < expected; ++bx) {
    threads.emplace_back([&, bx]() {
      threadIdx.x = 0u;
      try {
        for (uint32_t it = 1u; it <= iters; ++it) {
          uint32_t slot = it & 1u;
          uint32_t* buf = scratch.data() + slot * expected;
          if (it <= 4u && bx == (it % expected)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          buf[bx] = (it * 2654435761u) ^ (bx + 17u);
          tl_mhc_grid_barrier_seq(ctrl, expected);
          for (uint32_t j = 0u; j < expected; ++j) {
            uint32_t want = (it * 2654435761u) ^ (j + 17u);
            if (buf[j] != want) {
              errors.fetch_add(1u, std::memory_order_relaxed);
            }
          }
        }
      } catch (const DeadlockAbort&) {
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  if (g_timed_out.load(std::memory_order_relaxed)) {
    fprintf(stderr, "DEADLOCK expected=%u init=(%u,%u)\n", expected, init0, init1);
    return 1;
  }
  if (errors.load(std::memory_order_relaxed) != 0u) {
    fprintf(stderr, "RACE expected=%u init=(%u,%u) errors=%u\n",
            expected, init0, init1, errors.load());
    return 2;
  }
  if (require_zero_ctrl0_on_even && (iters % 2u == 0u) && ctrl[0] != init0) {
    fprintf(stderr, "UNBOUNDED_COUNTER expected=%u init0=%u final0=%u\n",
            expected, init0, ctrl[0]);
    return 3;
  }
  return 0;
}

int main() {
  const uint32_t grids[] = {1u, 2u, 3u, 7u, 16u, 32u, 40u, 48u};
  for (uint32_t g : grids) {
    if (int rc = run_case(g, 0u, 0u, 32u, true); rc != 0) {
      return rc;
    }
    if (int rc = run_case(g, 0u, 0x7FFFFFFEu, 8u, true); rc != 0) {
      return rc;
    }
    if (int rc = run_case(g, 0u, 0xFFFFFFFEu, 8u, true); rc != 0) {
      return rc;
    }
  }
  puts("ok");
  return 0;
}
"""


class MHCGridBarrierTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "needs a C++ compiler")
    def test_grid_barrier_resets_counter_and_survives_epoch_wrap(self) -> None:
        header = load_fused_norm_header()
        barrier_src = lower_ptx_to_host_cpp(extract_barrier_function(header))
        self.assertNotIn("asm", barrier_src)
        with tempfile.TemporaryDirectory(prefix="mhc-barrier-") as tmp:
            source = Path(tmp) / "barrier.cpp"
            binary = Path(tmp) / "barrier"
            source.write_text(HOST_SHIM + barrier_src + HOST_DRIVER, encoding="utf-8")
            build = subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++20",
                    "-O2",
                    "-pthread",
                    "-o",
                    str(binary),
                    str(source),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run(
                [str(binary)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual((run.returncode, run.stdout), (0, "ok\n"), run.stderr)


if __name__ == "__main__":
    unittest.main()
