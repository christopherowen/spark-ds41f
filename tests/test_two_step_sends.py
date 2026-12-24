"""The two-step decode all-reduce, without a GPU: which steps take it, where every byte
goes, that each rank ends with the sum the one-step all-reduce gives it, and that a
sliced producer rings for a block only once the whole block is staged.

The functions under test come from ``roce_direct.py``'s source text, because importing the
module needs TileLang. The device code is compiled for the host with stand-ins for the
primitives it calls."""

import ast
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "packages/spark_ds41/spark_ds41/tilelang/roce_direct.py"
HIDDEN = 5120
WORLDS = (3, 4, 5, 6, 7, 8)
# name -> (world, ring4, peers that share a cable)
SHAPES = {
    "tp2-direct": (2, False, 1),
    "tp3-triangle": (3, False, 1),
    "tp3-switched": (3, False, 2),
    "tp4-ring": (4, True, 1),
    "tp4-switched": (4, False, 3),
    "tp5-switched": (5, False, 4),
    "tp6-switched": (6, False, 5),
    "tp7-switched": (7, False, 6),
    "tp8-switched": (8, False, 7),
}


def load() -> types.SimpleNamespace:
    """The module's constants, plain functions and dataclasses, and its device source."""
    names = {
        "TILE_COLS", "TWO_STEP_MIN_ROWS", "TWO_STEP_MIN_SAVED_BYTES", "DIRECT_ROCE_MAX_ROWS",
        "DIRECT_ROCE_MODES", "_MODE", "_PACK_BYTES", "DirectRoceSpec", "TwoStepHandle",
        "configure_direct_roce", "two_step_part_tiles", "two_step_handle", "two_step_saved_bytes",
        "two_step_pays", "two_step_row_counts", "two_step_spec", "flag_bytes",
        "direct_spec_from_handle", "staged_row_cols", "staged_block_shift", "own_block_row_packs",
        "own_block_pack", "_ROCE_TWO_STEP_HELPER", "_ROCE_SLICE_HELPER", "slice_order_tile",
        "slice_order_other", "staging_spec", "two_step_staging_spec",
    }
    body = []
    for node in ast.parse(SOURCE.read_text()).body:
        targets = (
            [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign)
            else [node.target.id] if isinstance(node, ast.AnnAssign)
            else [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else []
        )
        if names.intersection(targets):
            body.append(node)
            names.difference_update(targets)
    assert not names, f"not found in {SOURCE.name}: {names}"
    space: dict = {"dataclass": dataclass, "replace": replace, "Any": Any}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), space)
    return types.SimpleNamespace(**space, space=space)


@dataclass(frozen=True)
class Handle:
    world: int
    ring4: bool = False
    peers_per_port: int = 1
    rank: int = 0
    slot_bytes: int = 4 << 20
    lanes: int = 2
    neighbor_lanes: int = 2
    slots: int = 2
    flag_stride: int = 128
    single_lane_max_bytes: int = 0
    slice_idx: int = 10


def handle(shape: str, **fields) -> Handle:
    world, ring4, peers = SHAPES[shape]
    return Handle(world=world, ring4=ring4, peers_per_port=peers, **fields)


class TwoStepChoiceTest(unittest.TestCase):
    def setUp(self):
        self.m = load()

    def first(self, shape: str, **fields) -> int | None:
        h = handle(shape, **fields)
        counts = self.m.two_step_row_counts(h, HIDDEN)
        if not counts:
            return None
        part = self.m.two_step_part_tiles(h.world, HIDDEN)
        limit = min(self.m.DIRECT_ROCE_MAX_ROWS, h.slot_bytes // (h.world * part * 256))
        self.assertEqual(counts, list(range(counts[0], limit + 1)), "one threshold, then every wider step that fits")
        return counts[0]

    def test_where_each_shape_starts(self):
        self.assertEqual(
            {shape: self.first(shape) for shape in SHAPES},
            {
                "tp2-direct": None, "tp3-triangle": 154, "tp3-switched": 77, "tp4-ring": 52,
                "tp4-switched": 35, "tp5-switched": 22, "tp6-switched": 17, "tp7-switched": 17,
                "tp8-switched": 17,
            },
        )

    def test_every_rank_chooses_the_same(self):
        for shape in SHAPES:
            world = SHAPES[shape][0]
            choices = {
                tuple(self.m.two_step_row_counts(handle(shape, rank=rank), HIDDEN)) for rank in range(world)
            }
            self.assertEqual(len(choices), 1, shape)

    def test_every_block_fits_the_slot(self):
        for shape in SHAPES:
            h = handle(shape)
            for rows in self.m.two_step_row_counts(h, HIDDEN):
                two = self.m.two_step_handle(h, HIDDEN)
                self.assertLessEqual(h.world * self.m.flag_bytes(two, rows, HIDDEN), h.slot_bytes)

    def test_a_slot_too_small_keeps_one_step(self):
        self.assertFalse(self.m.two_step_pays(handle("tp8-switched", slot_bytes=1 << 20), 192, HIDDEN))
        self.assertTrue(self.m.two_step_pays(handle("tp8-switched", slot_bytes=1 << 20), 96, HIDDEN))
        # At 4 MiB slots, TP4/TP5/TP8 fit 409 rows in two steps and TP6/TP7 fit 390 (>= 384 C64 uniform rows).
        for shape in ("tp4-ring", "tp4-switched", "tp5-switched", "tp8-switched"):
            self.assertEqual(self.m.two_step_row_counts(handle(shape), HIDDEN)[-1], 409, shape)
        for shape in ("tp6-switched", "tp7-switched"):
            self.assertEqual(self.m.two_step_row_counts(handle(shape), HIDDEN)[-1], 390, shape)
        # TP3 shapes keep 2 MiB slots (195 rows >= 96 uniform TP3 rows).
        for shape in ("tp3-triangle", "tp3-switched"):
            self.assertEqual(self.m.two_step_row_counts(handle(shape, slot_bytes=2 << 20), HIDDEN)[-1], 195, shape)

    def test_widths_that_leave_a_rank_empty_keep_one_step(self):
        self.assertEqual(self.m.two_step_part_tiles(12, HIDDEN), 0)  # 4 tiles each fill 10 ranks
        self.assertEqual(self.m.two_step_part_tiles(4, HIDDEN + 64), 0)
        self.assertEqual(self.m.two_step_part_tiles(2, HIDDEN), 0)

    def test_the_mode_switches_it_off(self):
        self.assertIsNotNone(self.m.two_step_spec(handle("tp4-ring"), HIDDEN))
        for mode in (False, "one-step"):
            self.m.configure_direct_roce(mode)
            self.assertIsNone(self.m.two_step_spec(handle("tp4-ring"), HIDDEN))
        with self.assertRaises(ValueError):
            self.m.configure_direct_roce("no")

    def test_only_the_staging_key_is_sliced(self):
        h = handle("tp4-ring")
        self.assertTrue(self.m.two_step_staging_spec(h, HIDDEN).sliced)
        self.assertFalse(self.m.two_step_spec(h, HIDDEN).sliced)
        self.assertEqual(self.m.staging_spec(h), self.m.direct_spec_from_handle(h))
        self.assertIsNone(self.m.two_step_staging_spec(handle("tp2-direct"), HIDDEN))
        self.m.configure_direct_roce("two-step")
        self.assertEqual(self.m.two_step_staging_spec(h, HIDDEN), self.m.two_step_spec(h, HIDDEN))

    def test_a_network_library_without_slice_counters_is_not_sliced(self):
        fields = {k: v for k, v in vars(handle("tp4-ring")).items() if k != "slice_idx"}
        self.assertFalse(self.m.two_step_staging_spec(types.SimpleNamespace(**fields), HIDDEN).sliced)

    def test_sliced_order_finishes_one_block_at_a_time_and_its_own_last(self):
        for world in WORLDS:
            for rank in range(world):
                two = self.m.two_step_handle(Handle(world=world, rank=rank), HIDDEN)
                spec = self.m.staging_spec(two)
                for others in (1, 7, 53):
                    grid = [(gx, gy) for gy in range(others) for gx in range(spec.row_tiles)]
                    order = [
                        (self.m.slice_order_tile(spec, gx, gy, others), self.m.slice_order_other(spec, gx, gy, others))
                        for gx, gy in grid
                    ]
                    self.assertEqual(sorted(order), sorted(grid))
                    blocks = list(dict.fromkeys(tile // spec.part_tiles for tile, _ in order))
                    self.assertEqual(blocks, [(rank + 1 + i) % world for i in range(world)])
                    runs = sum(a[0] // spec.part_tiles != b[0] // spec.part_tiles for a, b in zip(order, order[1:]))
                    self.assertEqual(runs, world - 1, "a block is left before it is finished")

    def test_one_step_layout_is_unchanged(self):
        spec = self.m.direct_spec_from_handle(handle("tp4-ring"))
        self.assertEqual((spec.part_tiles, self.m.staged_row_cols(spec, HIDDEN)), (0, HIDDEN))
        self.assertEqual(self.m.staged_block_shift(spec, 64, 1280), 0)
        self.assertEqual(self.m.slice_order_tile(spec, 3, 5, 9), 3)
        self.assertEqual(self.m.slice_order_other(spec, 3, 5, 9), 5)


SHIM = r"""
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#define __device__
#define __forceinline__ inline
#define ROCE_SLOTS 2
#define ROCE_MODE_EXCHANGE 0x80000000u
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
typedef unsigned int roce_u32;
typedef unsigned char roce_byte;
struct roce_pack { roce_u32 w[4]; };
static int ROCE_RANK, ROCE_WORLD, TL_PART_TILES, TL_ROW_TILES;
static struct { uint32_t bytes, seq; int count; } rung;
static roce_byte* roce_ptr(long long a) { return (roce_byte*)(size_t)a; }
static void roce_fence_acq_rel_gpu() {}
static roce_u32 roce_atomic_inc_acq_rel_gpu_u32(void* p, roce_u32 limit) {
  roce_u32* c = (roce_u32*)p; const roce_u32 old = *c; *c = old >= limit ? 0u : old + 1u; return old;
}
static void roce_st_release_gpu_u32(void* p, roce_u32 v) { *(roce_u32*)p = v; }
static roce_pack roce_ld_global_pack(const void* p) { roce_pack v; memcpy(&v, p, 16); return v; }
static roce_pack roce_ld_relaxed_sys_pack(const void* p) { return roce_ld_global_pack(p); }
static void roce_st_global_pack(void* p, roce_pack v) { memcpy(p, &v, 16); }
static roce_u32 roce_doorbell_anygrid(void*, roce_u32, roce_byte*, roce_u32 bytes, roce_u32 seq, void* r) {
  rung.bytes = bytes; rung.seq = seq; rung.count++; *(roce_u32*)r = seq; return 1u;
}
static std::vector<int> sent;  // the blocks rung for, in order
static roce_u32 roce_doorbell_sliced(void* parts, int part, roce_u32 done, roce_u32 goal, void* finished,
                                     roce_byte*, roce_u32 bytes, roce_u32 seq, void* r) {
  roce_u32* count = (roce_u32*)parts + part;
  *count += done; CHECK(*count <= goal);
  if (*count != goal) return 0u;
  *count = 0u; sent.push_back(part); rung.bytes = bytes; rung.seq = seq;
  if (++*(roce_u32*)finished != (roce_u32)ROCE_WORLD) return 0u;
  *(roce_u32*)finished = 0u; *(roce_u32*)r = seq; return 1u;
}
struct tl_tx { unsigned x; };
static thread_local tl_tx threadIdx;
static std::barrier<> warp(32);
static roce_u32 shfl[32];
static roce_u32 __shfl_sync(unsigned, roce_u32 v, int src) {
  shfl[threadIdx.x & 31u] = v; warp.arrive_and_wait();
  const roce_u32 got = shfl[src]; warp.arrive_and_wait(); return got;
}
"""

DRIVER = r"""
static int next_int() { int v; CHECK(scanf("%d", &v) == 1); return v; }
int main() {
  const int cases = next_int();
  for (int c = 0; c < cases; c++) {
    const int world = ROCE_WORLD = next_int(), rows = next_int(), cols = next_int();
    TL_ROW_TILES = next_int(); TL_PART_TILES = next_int();
    const int hidden = TL_ROW_TILES * 128;
    const uint32_t seq = (uint32_t)next_int();
    std::vector<int> shift(TL_ROW_TILES);
    for (int& s : shift) s = next_int();
    std::vector<std::vector<int>> own(world);
    for (auto& o : own) { o.resize(next_int()); for (int& v : o) v = next_int(); }

    const size_t slot = 4u << 20;
    std::vector<std::vector<uint8_t>> send(world), recv(world);
    std::vector<std::vector<uint16_t>> x(world);
    std::mt19937 rng(c);
    const int in = seq & 1, out = (seq + 1) & 1;
    ROCE_RANK = 0;
    const uint32_t block = tl_roce_block_bytes(rows);
    CHECK(tl_roce_exchange_bytes(rows) == (block | ROCE_MODE_EXCHANGE));
    CHECK((size_t)world * block <= slot);
    for (int r = 0; r < world; r++) {
      send[r].assign(2 * slot, 0xee); recv[r].assign((size_t)world * 2 * slot, 0xdd);
      x[r].resize((size_t)rows * hidden);
      std::vector<uint8_t> hit(slot, 0);
      for (int row = 0; row < rows; row++) for (int col = 0; col < hidden; col++) {
        const uint16_t v = x[r][(size_t)row * hidden + col] = (uint16_t)rng();
        const size_t at = ((size_t)row * cols + col) * 2 + shift[col / 128];
        CHECK(at + 2 <= (size_t)world * block && !hit[at]);
        hit[at] = 1; memcpy(&send[r][in * slot + at], &v, 2);
      }
    }
    for (int r = 0; r < world; r++) for (int p = 0; p < world; p++) if (p != r)      // the exchange
      memcpy(&recv[r][(p * 2 + in) * slot], &send[p][in * slot + (size_t)r * block], block);
    for (int r = 0; r < world; r++) {                                                // the block reduce
      ROCE_RANK = r;
      for (int pack : own[r]) for (int e = 0; e < 8; e++) {
        const size_t at = (size_t)pack * 16 + e * 2;
        CHECK(at + 2 <= block);
        uint16_t sum = 0, v;
        for (int p = 0; p < world; p++) {
          memcpy(&v, p == r ? &send[r][in * slot + (size_t)r * block + at] : &recv[r][(p * 2 + in) * slot + at], 2);
          sum = (uint16_t)(sum + v);
        }
        memcpy(&send[r][out * slot + at], &sum, 2);
      }
      uint32_t counters[4] = {seq - 1u, 0u, 0u, 0u};
      const unsigned ctas = 1u + rng() % 48u;
      rung.count = 0;
      for (unsigned i = 0; i < ctas; i++) {
        CHECK(counters[0] == seq - 1u && rung.count == 0);
        CHECK(tl_roce_share_block(counters, 1, 2, ctas, 0, rows, seq) == (i + 1 == ctas ? 1u : 0u));
      }
      CHECK(counters[0] == seq && counters[1] == 0u && counters[2] == seq + 1u);
      CHECK(rung.count == 1 && rung.bytes == block && rung.seq == seq + 1u);
    }
    for (int r = 0; r < world; r++) {                                                // a sliced producer
      ROCE_RANK = r;
      std::vector<uint32_t> counters(3 + world, 0u);
      std::vector<int> staged(TL_ROW_TILES, 0);
      sent.clear();
      int last = 0;
      for (int i = 0; i < TL_ROW_TILES; i++) {
        const int tile = (i + (r + 1) % world * TL_PART_TILES) % TL_ROW_TILES;
        while (staged[tile] < rows) {
          const int done = 1 + (int)(rng() % (unsigned)(rows - staged[tile]));
          staged[tile] += done;
          const size_t before = sent.size();
          CHECK(last == 0);
          last = (int)tl_roce_slice_epilogue(counters.data(), 1, 3, 2, tile, (uint32_t)done, (uint32_t)rows, 0, rows, seq);
          if (sent.size() > before)
            for (int t = sent.back() * TL_PART_TILES; t < TL_ROW_TILES && t < (sent.back() + 1) * TL_PART_TILES; t++)
              CHECK(staged[t] == rows);
        }
      }
      CHECK(last == 1 && counters[0] == 0u && counters[1] == 0u && counters[2] == seq);
      CHECK((int)sent.size() == world && sent.back() == r && rung.bytes == block && rung.seq == seq);
      for (int i = 0; i < world; i++) CHECK(sent[i] == (r + 1 + i) % world && counters[3 + i] == 0u);
    }
    for (int r = 0; r < world; r++) for (int p = 0; p < world; p++) if (p != r)      // the gather
      memcpy(&recv[r][(p * 2 + out) * slot], &send[p][out * slot], block);
    for (int r = 0; r < world; r++) {
      ROCE_RANK = r;
      std::vector<uint16_t> want((size_t)rows * hidden), got(want.size());
      for (int p = 0; p < world; p++) for (size_t i = 0; i < want.size(); i++) want[i] = (uint16_t)(want[i] + x[p][i]);
      for (size_t i = 0; i < want.size() / 8; i++)
        tl_roce_shared_copy(send[r].data(), recv[r].data(), slot, seq + 1u, got.data(), (long long)i);
      CHECK(got == want);
      const int row = (int)(rng() % rows), tile = (int)(rng() % TL_ROW_TILES);
      uint16_t lanes[32][16];
      std::vector<std::thread> threads;
      for (int t = 0; t < 32; t++) threads.emplace_back([&, t] {
        threadIdx.x = (unsigned)t;
        tl_roce_shared_pair_shfl8(send[r].data(), recv[r].data(), slot, seq + 1u, lanes[t], row, tile, t % 8, t / 8 != 3);
      });
      for (auto& t : threads) t.join();
      for (int t = 0; t < 32; t++) for (int e = 0; e < 16; e++)
        CHECK(lanes[t][e] == (t / 8 == 3 ? 0 : want[(size_t)row * hidden + tile * 128 + (t % 8) * 16 + e]));
    }
  }
  puts("ok");
}
"""


class TwoStepLayoutTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which(os.environ.get("CXX", "c++")), "needs a C++ compiler")
    def test_two_steps_give_every_rank_the_one_step_sum(self):
        m = load()
        cases = [(world, rows, seq) for world in WORLDS for rows, seq in ((17, 5), (64, 2), (192, 7), (384, 9))]
        numbers: list[int] = [len(cases)]
        for world, rows, seq in cases:
            two = m.two_step_handle(Handle(world=world), HIDDEN)
            specs = [
                m.direct_spec_from_handle(replace(two, base=Handle(world=world, rank=rank))) for rank in range(world)
            ]
            spec = specs[0]
            numbers += [world, rows, m.staged_row_cols(spec, HIDDEN), spec.row_tiles, spec.part_tiles, seq]
            numbers += [m.staged_block_shift(spec, rows, tile * 128) for tile in range(spec.row_tiles)]
            self.assertEqual(sum(m.own_block_row_packs(s) for s in specs), HIDDEN // 8)
            for s in specs:
                packs = [m.own_block_pack(s, index) for index in range(rows * m.own_block_row_packs(s))]
                numbers += [len(packs), *packs]
        with tempfile.TemporaryDirectory(prefix="two-step-") as tmp:
            source, binary = Path(tmp) / "layout.cpp", Path(tmp) / "layout"
            source.write_text(SHIM + m._ROCE_TWO_STEP_HELPER + m._ROCE_SLICE_HELPER + DRIVER)
            build = subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-pthread", "-o", str(binary), str(source)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run(
                [str(binary)], input=" ".join(map(str, numbers)), capture_output=True, text=True, timeout=120
            )
            self.assertEqual((run.returncode, run.stdout), (0, "ok\n"), run.stderr)


if __name__ == "__main__":
    unittest.main()
