# Zero-SM DirectMesh RoCE Collectives for SP Prefill

## Base

- Base commit: `812e95e95f8` (`exp/2026-12-17-prefill-sp-full-heads`, 64H SP full-head attention on top of `spark-ds41f:1214`).
- Causal variable: route sequence-parallel prefill collectives (AllGather, AllToAll/exchange) through `dgx-spark-networking v0.9.3` (`435fbe96f870`) Zero-SM `DirectMesh` (`SPARKNET_ROCE_DIRECT_MESH_MB=512`, `SPARKNET_ROCE_ALLGATHER_MAX_BYTES=4194304`, `SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=16777216`), keeping `_ASYNC_SINKHORN_MAX_ROWS=128` and the decode path untouched.

## Exact Commands

```bash
# Build and sync
bin/spark --cluster-config experiments/2026-12-17-prefill-direct-mesh/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-17-prefill-direct-mesh/tp4.json build image --apply
bin/spark --cluster-config experiments/2026-12-17-prefill-direct-mesh/tp4.json cluster sync --apply

# Start (after cooling every node < 49 C)
bin/spark --cluster-config experiments/2026-12-17-prefill-direct-mesh/tp4.json cluster start --replace --apply

# Determinism (3x --wide)
for i in 1 2 3; do python3 scripts/sonar_determinism.py http://127.0.0.1:8000 --wide; done

# Prefill ladder + 512K sanity
bin/spark sonar prefill http://127.0.0.1:8000 --label lever-a-r11-boot1 --sizes 4096,8192,16384,32768,65536,131072,262144 --repeats 3
bin/spark sonar prefill http://127.0.0.1:8000 --label lever-a-r11-512k --sizes 524288 --repeats 1

# Decode parity
python3 scripts/sonar_suite.py http://127.0.0.1:8000 --suite single-stream --out /tmp/lever-a-r11-c1
bin/spark sonar run http://127.0.0.1:8000 --mode closed --concurrency 16 --out /tmp/lever-a-r11-c16.json
```

(Same commands with `tp4-switched.json` on the switched 4-node pool `sp1..sp4`.)

## Results

### Switchless `tp4-ring` (`dgx1..dgx4`)

- Determinism: `3/3` `--wide` PASS (`0/0` token/logprob diffs across `c8`, `staggered`, `mixed`, `cached`, `again`, `mixed15`), exact `1214` SHA256 (`2567aa0de3e2...` / `c79510cd8176...`).
- Cold prefill (`tok/s`, 3 repeats/length):
  - **Boot 1:** `4K: 7,728` | `8K: 9,921` | `16K: 10,929` | `32K: 11,690` | `65K: 11,948` | `131K: 12,202` | `262K: 12,189` (peak `12,334`)
  - **Boot 2 (cooled 45 C):** `4K: 7,719` | `8K: 9,924` | `16K: 10,941` | `32K: 11,613` | `65K: 11,968` | `131K: 12,207` | `262K: 12,183` | `512K: 12,095`
  - vs `1214` baseline (`32K: 10,127` | `131K: 10,747` | `262K: 10,750`): **`+13.5%` to `+15.4%`**.
- Decode parity (vs `1209-tp4` reference `c1: 90.06`, `c16: 282.14`):
  - `single-stream` (`c1`): **`90.83 ± 2.65% tok/s`** (`37.06 steps/s`, `failed: 0`).
  - `c16`: **`285.77 ± 0.58% tok/s`** (`8.05 steps/s`, `failed: 0`, `+1.3%`).
- Memory & fabric health: `MemAvailable = 13.14 / 15.13 / 15.26 / 14.98 GiB`, `packet_seq_err` delta `= 0` across all 16 ports, post-readiness JIT compiles `= 0`.

### Switched `tp4-switched` (`sp1..sp4`)

- Determinism: `3/3` `--wide` PASS (`0/0` diffs, exact `1214` SHA256).
- Cold prefill (`tok/s`, 3 repeats/length):
  - **Boot 1:** `4K: 7,420` | `8K: 9,422` | `16K: 10,248` | `32K: 10,955` | `65K: 11,318` | `131K: 11,504` | `262K: 11,479`
  - **Boot 2 (cooled 47 C):** `4K: 7,448` | `8K: 9,328` | `16K: 10,346` | `32K: 10,927` | `65K: 11,370` | `131K: 11,518` | `262K: 11,492` | `512K: 11,357`
- Decode parity:
  - `single-stream` (`c1`): **`87.83 ± 2.17% tok/s`** (`failed: 0`).
  - `c16`: **`278.62 ± 0.58% tok/s`** (`7.861 steps/s`, `failed: 0`).
- Memory & fabric health: `MemAvailable = 12.20 / 14.14 / 12.83 / 14.17 GiB`, `packet_seq_err` delta `= 0`, post-readiness JIT compiles `= 0`.

## Unfavorable Intermediate Runs Recorded

- `r9` (multi-launch `B=4` banded W2 with `768 MiB` slab): measured `11,375 tok/s` at 131K on `tp4-switched` (`-129 tok/s` vs `r11` `B=1` unbanded `512 MiB` at `11,504 tok/s`) because 4 separate W2 kernel launches re-read `hq` from DRAM 4x. Reverted to `B=1` unbanded (`512 MiB`).
- `r8` (carried `_ASYNC_SINKHORN_MAX_ROWS=8192` from a prior experiment): triggered CUDA graph use-after-free (`Xid 13`/`Xid 31 FAULT_PDE`) when eager prefills `> 128` rows replaced `_SINKHORN_SCRATCH` after graph capture. Fixed in `r11` by restoring `_ASYNC_SINKHORN_MAX_ROWS=128`; zero crashes across all subsequent boots and tests.

## Conclusion

**Keep.** Zero-SM `DirectMesh` (`512 MiB`, unbanded) delivers `+13.5%` to `+15.4%` cold prefill on `tp4-ring` (and `11.5K tok/s` on `tp4-switched`), exact 0-ULP determinism, zero RDMA errors, zero JIT compiles, and beats `1209-tp4` on both `c1` and `c16` decode.
