# Contributing

This repository owns deployment composition, configuration, the `spark_ds41`
runtime package (`packages/spark_ds41/`), experiments, and evidence. It does not
replace the vLLM, TileLang, SparkNet, NCCL, FlashInfer, or CUTLASS projects.

For a deployment or `spark_ds41` change, open a branch here and follow
`docs/methodology.md`. For upstream source work, first identify the owner in
`upstreams.lock.json`, prepare that tree with `bin/spark upstream prepare NAME`,
and create one narrowly scoped branch in the appropriate source fork. Do not
combine unrelated changes across upstream projects into one contribution.

Remote names have fixed meanings:

- `upstream` is the canonical external project;
- `origin` is Christopher Owen's fork of that project, when recorded;
- this repository's `origin` is only the deployment repository.

After an upstream merge, advance the pinned commit, remove any now-redundant
local patch, rebuild one immutable image, and qualify it as an experiment before
promotion. Preserve the upstream pull-request link and benchmark receipts in the
promotion commit.

Operational changes are deployed only from a clean, published commit with
`bin/spark cluster sync --apply`. Do not add credentials, node-local environment
files, caches, or private benchmark inputs, and do not synchronize a working tree
with rsync or scp.
