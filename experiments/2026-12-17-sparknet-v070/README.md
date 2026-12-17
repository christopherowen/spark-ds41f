# sparknet v0.7.0 (`dgx-spark-networking v0.7.0`) on `tp4-ring`

## Hypothesis

Upgrading `sparknet` from `v0.6.0` + 2 local patches (`candidate-83/sparknet/series`) to
upstream `dgx-spark-networking v0.7.0` (`f9bb59beaa1a`, 0 local patches):

1. Preserves all `v0.6.0` + local-patch functionality (event-driven futex idle parking,
   prefill poll-busy mode, `0.0` idle wakeups/s, exact TileLang PDL compliance, and
   `ROCE_ABI_VERSION == 10`).
2. Reduces `tp4-ring` collective latency on medium-to-large decode batches (`>= 64 KiB`,
   e.g. `M >= 8` rows / `c8`–`c32`) via cut-through chunked `ring4` relay (3-tier adaptive
   chunks of 32 / 64 / 128 KiB, forwarding hop-2 on chunk 0 instead of store-and-forward
   of the full half-payload).
3. Reduces small-collective overhead (`<= 4 KiB` default, or `<= 16 KiB` when retuned via
   `SPARKNET_ROCE_SINGLE_LANE_MAX_BYTES=16384`) via single-lane `ROCE_MODE_SINGLE_LANE`
   dispatch (halving doorbells, CQEs, and GPU flag polls) and `256 B` inline RDMA.

## Base and Single Causal Variable

- **Base commit:** `759419e964f76b9df154a9828ebe1dd3760687a4` (`spark-ds41f-1214`)
- **Single variable:** `sparknet` pinned at `dgx-spark-networking v0.7.0`
  (`f9bb59beaa1aaef62e5bc9898c40c8f61e3e1761`, tree `35b363e1aafc44bcd034b03aec5bfeb9c2e36130`,
  `patch_count: 0`). `vllm`, `nccl`, `tilelang`, `spark_ds41`, base image, model checkpoint,
  and all serving arguments are identical to `spark-ds41f-1214`.
- **Retuned constant (optional second sweep arm):** `SPARKNET_ROCE_SINGLE_LANE_MAX_BYTES`
  (`4096` default in `tp4.json` vs `16384` in `tp4-sl16k.json`, covering single-row
  decode collectives on 1 HCA lane).

## Acceptance Criteria

1. Offline & in-image gates pass: `bin/spark doctor`, `pytest tests/test_doctor.py`,
   `pytest tests/test_source_locks.py`, in-container `test_deepseek_v41_tilelang_pdl.py`
   (0 PDL violations), and `test_sparknet_roce_health.py`.
2. Correctness gate passes on live `tp4-ring` (determinism, zero failures, zero RDMA
   `packet_seq_err` delta).
3. Performance shows repeatable improvement across two independent boots on `tp4-ring`
   (`sonar engine` decode step grid, `c16`/`c32` decode, and `prefill`), with no
   material regression in any shape, memory headroom, or idle CPU wakeups.

## Exact Commands

```sh
# Offline checks
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4.json doctor
python3 -m pytest tests/test_doctor.py tests/test_source_locks.py

# Prepare and build image on dgx1 (from published commit)
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4.json build check
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4.json build image --apply

# Distribute and run inside shared cluster window
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-dev.json cluster sync --apply
bin/spark --cluster-config experiments/2026-12-17-sparknet-v070/tp4-dev.json cluster start --replace --apply
```

## Results

_Pending live build and measurement._
