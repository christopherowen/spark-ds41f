"""shares.py: the search for a block's rows (`tl_request_share`) against a plain reference, on 400 random steps of requests of 1 to 31 rows, with dead rows, texts of 1 to
524,288 positions and 128, 192 or 1,000 blocks. Every live row must be in one group with rows of its own request only, and every share given out once.

    docker run --rm --gpus all -v CHECKOUT:/w:ro -v THIS_FILE:/s.py:ro --entrypoint python3 IMAGE /s.py
"""
import re, subprocess
src=open("/w/packages/spark_ds41/spark_ds41/tilelang/indexer.py").read()
h=re.search(r'_REQUEST_SHARE_HEADER = r"""(.*?)"""',src,re.S).group(1)
main='''
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <tuple>
'''+h+'''
__global__ void probe(const int* l, const int* p, const int* a, int rows, int tw, int spread, int blocks, int* out) {
  __shared__ int s[300];
  int f = tl_request_share(l, p, a, s, rows, tw, 128, 524288, 6, spread, blockIdx.x, blocks);
  if (threadIdx.x == 0) out[blockIdx.x] = f;
}
int main() {
  int bad = 0, cases = 0; const int tw = 4096, most = 128;
  int *dl, *dp, *da, *dout; cudaMalloc(&dl, most * 4); cudaMalloc(&dp, most * tw * 4); cudaMalloc(&da, 4); cudaMalloc(&dout, 1024 * 4);
  std::vector<int> p(most * tw);
  srand(5);
  for (int c = 0; c < 400; ++c) {
    int blocks = (c % 3 == 0) ? 128 : (c % 3 == 1) ? 192 : 1000, spread = 1 + c % 4, act = 524288;
    std::vector<int> l, req; int top = 1 << (rand() % 20);
    while (l.size() < most) {
      int n = 1 + rand() % 31, live = rand() % (n + 1), text = 1 + rand() % top;
      if (l.size() + n > (size_t)most || rand() % 12 == 0) break;
      for (int r = 0; r < n; ++r) { l.push_back(r < live ? text + r / 2 : 0); req.push_back(req.empty() || r == 0 ? (int)l.size() : req.back()); }
    }
    int rows = l.size(); if (!rows) continue; ++cases;
    for (int r = 0; r < rows; ++r) for (int k = 0; k < tw; ++k) p[r * tw + k] = req[r] * 5000 + k;
    cudaMemcpy(dl, l.data(), rows * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, p.data(), rows * tw * 4, cudaMemcpyHostToDevice); cudaMemcpy(da, &act, 4, cudaMemcpyHostToDevice);
    std::vector<int> out(blocks);
    probe<<<blocks, 128>>>(dl, dp, da, rows, tw, spread, blocks, dout); cudaMemcpy(out.data(), dout, blocks * 4, cudaMemcpyDeviceToHost);
    if (cudaGetLastError() != cudaSuccess) { printf("CUDA error\\n"); return 1; }
    // every live row in exactly one group, a group of one request, its shares 0..n-1 each once
    std::map<int, std::pair<int, std::vector<int>>> g; int empty = 0;
    for (int b = 0; b < blocks; ++b) { int f = out[b]; if (!(f >> 7 & 7)) { ++empty; continue; } auto& e = g[f & 127]; e.first = f >> 7 & 7; e.second.resize(f >> 20); int s = f >> 10 & 1023; if (s >= f >> 20) { ++bad; continue; } ++e.second[s]; }
    std::vector<int> seen(rows); int live = 0, before = bad;
    for (auto& [row, e] : g) { for (int k = 0; k < e.first; ++k) { if (row + k >= rows || !l[row + k] || req[row + k] != req[row]) ++bad; else ++seen[row + k]; } for (int x : e.second) bad += x != 1; }
    for (int r = 0; r < rows; ++r) { live += l[r] > 0; bad += seen[r] != (l[r] > 0); }
    bad += live ? empty != 0 : empty != blocks;
    if (bad != before && bad < 40) printf("case %d: rows %d blocks %d live %d groups %zu empty %d\\n", c, rows, blocks, live, g.size(), empty);
  }
  printf("%d random steps, %d faults\\n", cases, bad);
}
'''
open("/tmp/m.cu","w").write(main)
r=subprocess.run("nvcc -std=c++17 -O3 -arch=sm_121 /tmp/m.cu -o /tmp/m 2>&1 || nvcc -std=c++17 -O3 -arch=sm_120 /tmp/m.cu -o /tmp/m 2>&1; /tmp/m",shell=True,capture_output=True,text=True); print(r.stdout[-3500:], r.stderr[-1500:])
