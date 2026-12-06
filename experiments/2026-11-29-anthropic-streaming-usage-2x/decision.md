# Decision

Status: **promote**

Pure serving metadata bug fix (`+14 / -1` lines across two entrypoint files) with zero effect on model arithmetic, determinism, or throughput. Eliminates the 2x streaming `/v1/messages` context-size double-count verified both on synthetic boundary probes (`runs/verify-usage-2026-11-29.txt`, exact `prompt=1021` boundary) and in a 172-turn / `600K` live Claude Code soak (`0` double-count events, `0` compacts).
