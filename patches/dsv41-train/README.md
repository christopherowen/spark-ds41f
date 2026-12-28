# Trainer patch stack

Base: `exploitintel/dsv41-train@aa2cbb507367bfeaf562d6ccd365de5d3d789206`, pinned in
`config/trainer.json`. The trainer is the work of Exploit Intel and MIT licensed; `LICENSE` is its
licence and covers the code these patches change. Its own documentation is in its repository.

- `0001` `DSV41_ENGRAM_ON_DISK=1`: a rank reads the Engram rows of its own tokens from its own copy of
  the checkpoint instead of holding a shard of the tables. Shapes of three and four nodes need the memory.
- `0002` the output head's 129,280 rows may split unevenly, the last rank holding fewer. The trainer
  refused three nodes over this and over attention head counts it does not split. Where the rows
  divide, every rank holds the rows it held.
- `0003` the memory gate (`gate3`) takes `--moe-chunk-tokens`, `--ce-chunk-tokens` and
  `--available-gib` as training does, so it measures the run a shape really trains with.
- `0004` CUDA distributed training runs every device collective (`all_reduce`, `all_gather_into_tensor`,
  `reduce_scatter_tensor`, `broadcast`, `reduce`, and variable-split `all_to_all_single`) directly over
  SparkNet's `DirectMesh` ConnectX-7 RoCE backend (`cpu:gloo,cuda:sparknet`) across `direct`, `switched`,
  `chain3`, and `ring4` fabrics without initializing NCCL or needing a separate neighbour-send ring pass.

None changes a value the trainer computes. All carry tests for the trainer's own suite. None has been
submitted upstream; when upstream takes one, move the pin and drop the patch.

To change the series: apply it to the pinned revision, commit there, export with `git format-patch`,
and set `patched_tree` in `config/trainer.json` to the new `git rev-parse HEAD^{tree}`.
`bin/spark train checkout` refuses a checkout whose tree differs.
