# Read gathered prefill activations from device memory

**Status: not built, not measured on a GPU.** Base commit: the idle-steering overlap fix (`8f4ccc31845`). Without that fix the overlap does not run and this change does nothing.

**One variable:** where the experts read the gathered MXFP8 rows in the prefill overlap.

## Why

The overlap gathers each layer's activations inside DirectMesh's slab, which is `mmap` memory registered with CUDA. The shared experts and the routed W1/W3 kernel then read those rows in place. W1/W3 reads a row once for each expert tile it is routed to and once per column block, so a row is read many times and written once.

SparkNet's own comment says the registered slab keeps full GPU L2 caching. If that holds for these kernels, this change only adds a copy and loses. If the slab still costs something on repeated reads, one copy into device memory pays for itself.

## Change

- The gather itself is unchanged, in place in the slab.
- After each half arrives, its values and scales are copied once into the overlap's existing device scratch. The shared experts and the routed experts read that copy.
- Routing weights and indices are read once, so they stay in the slab.

The copy is about 97 MB a layer at 18,432 rows of 5,120 values. No memory is added: the scratch is already allocated.

## Checks

`test_overlapped_experts_read_device_rows` drives the real `run_ab_ffn_sp` with a CPU stand-in for the mesh. It checks that no expert reads from the slab and that both halves carry the right rank's bytes. CPU tensors cannot show a stream race; the copies sit where the overlap's other branch already makes the same ones.

## To measure

`prefill.json`: the control is the idle-steering image, then this image twice. Compare 131K and 262K time to first token. In a trace, compare W1/W3 and shared-expert time against the added copies. Drop the change if the total is not lower.
