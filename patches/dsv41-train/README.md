# Trainer patch stack

Base: `exploitintel/dsv41-train@aa2cbb507367bfeaf562d6ccd365de5d3d789206`, pinned in
`config/trainer.json`. The trainer is the work of Exploit Intel and MIT licensed; `LICENSE` is its
licence and covers the code these patches change. Its own documentation is in its repository.

Each patch adds one setting, off unless a shape in `config/trainer.json` turns it on:

- `0001` `DSV41_RING_EXCHANGE=1`: the expert exchange uses neighbour sends only. `tp4-ring` needs it:
  its nodes have links to their neighbours alone ([switchless-topology.md](../../docs/switchless-topology.md)).
- `0002` `DSV41_ENGRAM_ON_DISK=1`: a rank reads the Engram rows of its own tokens from its own copy of
  the checkpoint instead of holding a shard of the tables. The four-node shapes need the memory.

Neither changes a value the trainer computes. Both carry tests for the trainer's own suite. Neither
has been submitted upstream; when upstream takes one, move the pin and drop the patch.

To change the series: apply it to the pinned revision, commit there, export with `git format-patch`,
and set `patched_tree` in `config/trainer.json` to the new `git rev-parse HEAD^{tree}`.
`bin/spark train checkout` refuses a checkout whose tree differs.
