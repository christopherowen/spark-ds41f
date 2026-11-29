# Decision

Status: **promote**

Backward-compatible opt-in (`default=128` preserves `1126` bit-identical determinism). At `VLLM_DS41_CED_REPLAY_WINDOW=2560`, restores exact 5-decimal `t=0` logprob parity against full prefill (`runs/ced-2560-parity-2026-11-29.txt`, `runs/ced-3500t-compaction-2026-11-29.txt`) with 0% pure-decode regression (`R=8` `211.2 tok/s` vs `210.0 tok/s` reference).
