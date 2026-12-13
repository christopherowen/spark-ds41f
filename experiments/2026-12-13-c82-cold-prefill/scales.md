# TP4 expert scale traffic

The [GPU comparison](crossover.md) checks the selected warp maximum
at all three heights. The [two service boots](coverage_service.md)
measure it together with the other expert and decoder changes.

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

## Common fused path

At a2ed0039b2a418985caf638c65dfd53d53fb12d8 the common fused
gate applies the same monotone map to each rounded BF16 magnitude
before reducing its unsigned exponent. Every lane in the warp
belongs to that group. The separate activation kernel uses smaller
subgroups and cannot use this full-warp maximum as written. The
grouped scale loads remain confined to the comparison script.

The CPU check covered all 65,536 BF16 patterns including infinities,
both signs of zero and NaNs, a monotonicity check and 133,120
simulated warps. CUDA compilation for sm_121a produced the following
static counts. Each row preserved registers, shared bytes, QMMA
count and zero spills. The 64-row trial used a second width that
still selects that kernel. [All 16 builds](scales.json) include
the four packed comparisons and four combined comparisons.

| Rows per tile | Gate width | Instructions before | After | Old SHFL | New REDUX | Registers | Shared bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1152 | 3086 | 3014 | 40 | 8 | 96 | 58240 |
| 32 | 1152 | 5027 | 4867 | 80 | 16 | 134 | 64768 |
| 64 | 1536 | 8053 | 7733 | 160 | 32 | 191 | 77440 |
| 128 | 1152 | 6350 | 6030 | 160 | 32 | 182 | 68864 |

Reproduce from the checkout on the DGX with the local r21 image.
The two earlier attempts used the same command at their named revisions.
Run the comparison script at the revision containing the saved data.

```sh
E=experiments/2026-12-13-c82-cold-prefill
image=sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a
base=ad55d4d48310b0df4527d9572a35cd31abced8cd
python3 -B "$E/check_mounts.py" "$image" --base "$base" --profile joint-wave.json --test scale_work.py > "$D/scales-$rev.txt"
python3 -B "$E/check_scales.py" "$D/scales-$rev.txt"
```

With no argument `check_scales.py` checks the saved records and
table offline. These tests use no GPU time and make no serving calls.
The [coverage check](coverage.md) describes the dispatch constraints.

### Reproduction check

At c1e21d7a44d the 16 fresh builds matched the stored results.
The packed-load controls emitted eight TileLang warnings about
`sfa_row` being read before initialization. With one group per
thread the experiment read element zero while the producer used
an unrolled index. At 0898af32c15 the control uses the same index
domain as its producer. The identical command above, capturing
stderr as well, gave zero such warnings. All fields in all 16
compilation records still matched, including the packed controls.
The serving implementation does not include that packing trial.
