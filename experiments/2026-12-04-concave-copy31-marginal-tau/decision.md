# Decision: Promote Candidate (2-Boot Confirmed, Lossless)

- **Quality:** 100% bit-exact (`22/40`, digest `96ecea5a5fa4d17c`, `0` errors) across all 7 exploration arms, both confirmation boots (`exp6-combo-b1` and `exp6-combo-b2`), and post-deploy live production verification.
- **2-Boot Confirmed Gains vs. stock `spark-ds41f:1126`:**
  - `c1_copy_edit`: `+34.4%` (`256.6 → 344.8 tok/s`, `+88.2 tok/s`)
  - `sessions6` r1 / r2 agg: `+4.5%` / `+4.5%` (`197.9 → 206.9`, `211.8 → 221.3`)
  - `c1_refactor_edit`: `+3.5%` (`168.3 → 174.2 tok/s`)
  - `c1_code`: `+3.3%` (`129.9 → 134.2 tok/s`)
  - `c1_thinking`: `+1.5%` (`102.1 → 103.6 tok/s`)
  - `128K` cold prefill: `+2.6%` (`8,373 → 8,594 tok/s`)
  - `short_behind_128k` TTFT: `-13.1%` (`3.41s → 2.96s`)
  - `c16` / `c32`: `+0.9%` / `+1.3%` (peak `c32` `528.9 tok/s`)
  - `c1_prose` / `c4` / `c8`: `-0.1%` / `-0.1%` / `-1.2%` (neutral within run noise)
- **Risk / Surface Area:** Minimal (~30 lines of env-gated Python across `speculative.py` and `adaptive_verification.py`, zero GPU kernel changes, stays within 1-warp `32`-slot `dead_rows` boundary).
