# Decision: 2-Boot Confirmed Lossless Follow-Up to `#1361`

- **Quality:** 100% bit-exact (`22/40`, digest `96ecea5a5fa4d17c`, `0` errors) across `exp7a`, both `exp7b` confirmation boots, and post-deploy live production verification.
- **2-Boot Confirmed Gains (`exp7b-short8-init12`, stacked on `#1361`, vs. stock `1126`):**
  - `c1_copy_edit`: `+34.9%` (`256.6 → 346.1 tok/s`)
  - `c1_refactor_edit`: `+7.5%` (`168.3 → 180.9 tok/s`, vs `+3.5%` in `#1361` alone)
  - `sessions6` r1 / r2 agg: `+5.6%` / `+5.3%` (`197.9 → 209.1`, `211.8 → 223.1`)
  - `c1_code`: `+4.7%` (`129.9 → 136.0 tok/s`, peak `142.3`)
  - `c1_thinking`: `+3.3%` (`102.1 → 105.5 tok/s`, peak `108.8`)
  - `c4` / `c8` / `c16` / `c32`: `+1.4%` / `+2.5%` / `+1.1%` / `+3.4%` (peak `c32` `540.9 tok/s`)
  - `128K` cold prefill: `+4.1%` (`8,373 → 8,720 tok/s`), `short_behind_128k`: `-14.4%` (`3.41s → 2.92s`)
- **Surface area:** 1 Python file (`copy_drafts.py`), 0 GPU kernel changes, default-off unless env vars are set.
