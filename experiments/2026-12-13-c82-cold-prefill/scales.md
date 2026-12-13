# TP4 expert scale traffic

Base ad55d4d48310b0df4527d9572a35cd31abced8cd. Use the existing
joint-wave profile. This is an offline study of the 128-row gate
on the registered 2,560 replay path. Check two independent changes
and their interaction without starting or stopping a server.

* Apply the existing scale transform before taking the maximum,
  then take the warp maximum of the unsigned code in hardware.
  The input is the same rounded BF16 SwiGLU result.
* Read each activation row's 40 existing scale words in groups of
  four. The scale inputs to the matrix multiplies retain their
  original order and encoding. Two shared buffers can alternate
  between adjacent groups on the two-stage schedule.

First validate all BF16 patterns and the staging schedule. Compile
the exact profile's gate in a CPU container to compare static
instructions and resource usage. Do not infer latency from these
counts. Measure outputs and serving performance before adopting
any change.

## First results

With the original gate height of 128, the compiler emitted 160
shuffle instructions in the original binary. It emitted 32 integer
warp maxima and zero shuffles for the transformed gate. Register
use held at 182, with no spills or extra shared memory. The two
scale buffers added 4,096 bytes of shared memory and increased
register use from 182 to 222. Keep that second idea in the offline
test until measurement supports it. Compile the maximum change in
the common fused SwiGLU function for all input lengths. This has no
per-request switch and does not change which layers use fusion.

The first CPU run at c3337a384ae passed the arithmetic and
alignment tests. The external listing step could not locate nvdisasm.
The retry at 67fef80c5ce used the reader already packaged in
Triton. These static counts cover the complete kernel including
unrolled paths. They cannot establish GPU latency.

| Version | Static instructions | Registers | SHFL | REDUX | LDGSTS | QMMA |
|---|---:|---:|---:|---:|---:|---:|
| base | 6350 | 182 | 160 | 0 | 35 | 256 |
| redux | 6030 | 182 | 0 | 32 | 35 | 256 |
| pack | 6271 | 222 | 160 | 0 | 32 | 256 |
| both | 5951 | 222 | 0 | 32 | 32 | 256 |
