import subprocess, time, torch, ctypes, tempfile, pathlib
src = r'''
#include <cuda_runtime.h>
#include <cstdio>
__global__ void spin(long long* out, long long cycles) { long long a = clock64(); while (clock64() - a < cycles); out[0] = clock64() - a; }
__global__ void mads(float* out, int n) { float x = out[threadIdx.x], y = 1.0001f; long long a = clock64(); for (int i = 0; i < n; ++i) { x = fmaf(x, y, 0.5f); } out[threadIdx.x] = x; }
extern "C" void run() {
  long long* p; cudaMalloc(&p, 8); float* f; cudaMalloc(&f, 4096); cudaMemset(f, 0, 4096);
  for (int r = 0; r < 3; ++r) for (long long c : {20000000LL, 200000000LL}) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a); spin<<<1, 1>>>(p, c); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); long long got; cudaMemcpy(&got, p, 8, cudaMemcpyDeviceToHost);
    cudaEventRecord(a); mads<<<48, 32>>>(f, 20000000); cudaEventRecord(b); cudaEventSynchronize(b); float ms2; cudaEventElapsedTime(&ms2, a, b);
    printf("spin %lld cycles in %.3f ms = %.0f MHz; 20M dependent fma %.2f ms = %.2f ns each\n", got, ms, got / ms / 1e3, ms2, ms2 * 1e6 / 2e7);
  }
  fflush(stdout);
}
'''
d = pathlib.Path(tempfile.mkdtemp()); (d / "c.cu").write_text(src)
subprocess.run(["nvcc", "-shared", "-Xcompiler", "-fPIC", "-arch=sm_121a", "-o", str(d / "c.so"), str(d / "c.cu")], check=True)
ctypes.CDLL(str(d / "c.so")).run()
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active", "--format=csv,noheader", "-lms", "400"], stdout=subprocess.PIPE, text=True)
for dtype in (torch.bfloat16, torch.float32):
    a, b = (torch.randn(8192, 8192, device="cuda", dtype=dtype) for _ in range(2))
    torch.mm(a, b); torch.cuda.synchronize(); t = time.time()
    n = 60 if dtype == torch.bfloat16 else 20
    for _ in range(n): torch.mm(a, b)
    torch.cuda.synchronize(); s = time.time() - t
    print(dtype, f"{n * 2 * 8192**3 / s / 1e12:.1f} TFLOPS", flush=True)
smi.terminate(); print(smi.stdout.read())
