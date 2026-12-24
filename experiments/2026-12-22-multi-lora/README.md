# Multi-LoRA Co-Serving Over spark-ds41f-1221

This experiment layers multi-adapter LoRA co-serving and per-adapter KV
prefix-cache isolation on top of the frozen `spark-ds41f-1221` stack without
modifying `upstreams.lock.json` or `experiments/2026-12-18-tilelang-prefill/`.

## vLLM Integration Seam

`vllm/series` includes the 44 frozen `2026-12-18-tilelang-prefill` vLLM
patches and appends:

- `0045-Support-multiple-LoRA-aliases-and-per-adapter-KV-salts.patch`

Patch `0045` extends `0042-Add-LoRA-alias-serving-and-KV-hash-isolation.patch`
so `BaseServing._mark_steering` marks requests with the requested served model
name when multiple adapters are configured via `VLLM_DS41_LORAS` (preserving
the boolean `True` mark for single-adapter configs) and
`generate_block_hash_extra_keys` uses `lora_endpoint.block_hash_key()` to salt
block 0 distinctly per adapter.

## Building

Prepare, verify, and build a clean image from the pinned experimental lock and
manifest using the selecting overlay profile `experiments/2026-12-22-multi-lora/tp4.json`:

```sh
bin/spark --cluster-config experiments/2026-12-22-multi-lora/tp4.json build prepare
bin/spark --cluster-config experiments/2026-12-22-multi-lora/tp4.json build check
bin/spark --cluster-config experiments/2026-12-22-multi-lora/tp4.json build image --apply
```

If patches or `packages/spark_ds41` are edited further, refresh the pinned
identifiers first with:

```sh
bin/spark --cluster-config experiments/2026-12-22-multi-lora/tp4.json build prepare --lock
```

## Runtime Fail-Closed Guards

- If an image built without patch `0045` is booted with multiple adapters in
  `VLLM_DS41_LORAS`, `DeepseekV41ModelState.add_request` raises `RuntimeError`
  on any unnamed boolean `ds41_lora=True` mark rather than silently dispatching
  stock weights.
- Any unknown non-empty named `ds41_lora` mark also raises `RuntimeError`.
