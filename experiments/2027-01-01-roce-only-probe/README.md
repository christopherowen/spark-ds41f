# RoCE-only correctness-probe compatibility

Base: `f03d138a1d47d80e078d7ad517d2b63a2cf8f9c0`.

Intended variable: standalone collective correctness tooling only. Runtime,
profile, image inputs and numerical tolerances are unchanged.

The probe previously required PyNCCL even when the profile deliberately disables
it and selects DirectMesh. It also captured every correctness operation,
including larger reduce-scatter transfers supported only eagerly. This change
validates the selected communicator, uses it for control collectives, and queries
operation eligibility inside capture. Every payload retains eager reference
checks; eligible operations retain four graph replays. Eager-only operations
are checked again after each input update and are named in the receipt. Transport
health, proxy activity and refusal of a fallback-only pass remain enforced.

## Validation commands

Run on a DGX in an isolated checkout of this public branch:

```sh
python3 -m unittest discover -s tests -p 'test_probe_collectives.py'
python3 -m unittest discover -s tests
bin/spark doctor
git diff --check
```

For a separately reserved, stopped serving group, generate one model-free
correctness command per configured node and launch all ranks together:

```sh
bin/spark --cluster-config <profile.json> fabric probe <node> --master-port 29999
```

The profile and node map must describe the operator's own ring. These commands
are a reproduction recipe, not a claim of a new hardware run on this public base.

## Earlier hardware qualification and unfavorable attempts

The same two-file implementation was qualified in a private deployment on a
four-Spark TP4 ring using the candidate-90 runtime. Two fresh process groups
passed all eager and eligible graph reference checks across all four HCAs.
This is correctness evidence, not a performance comparison or a hardware run of
the rebased public branch. Raw site records remain private.

Earlier attempts are retained in the private run record:
- The unmodified probe rejected the intentionally absent PyNCCL communicator.
- Removing that assumption alone exposed unsupported graph reduce-scatter.
- Querying eligibility before capture still failed because eligibility changes
  while capture is active.
- The final capture-aware variant passed transport and client acceptance;
  a separate doctor failure concerned a pre-existing host reserve mismatch.

Synthetic tests exercise both communicator policies, reject incomplete RoCE-only
initialization, refuse Torch GPU-group fallback, and model reduce-scatter that
is accepted eagerly but rejected during capture. Larger correctness payloads
remain checked eagerly rather than being silently dropped.

## Scope and limitations

No model-quality, throughput or latency claim is made. No source rebuild is
needed for this host-side probe change, and no external patch series changes.
The optional `--benchmark` path retains its existing graph-only behavior;
this change qualifies the default correctness path, not oversized graph-only
benchmark payloads. No additional GPU probe is run alongside production.
CPU validation results are recorded below.

## Public-branch CPU results

On a DGX isolated checkout of the two-file patch rebased onto the base above:

- Targeted suite: 10 tests passed.
- Full suite: 1,354 tests passed, with two skips.
- Initial static doctor invocation without a node map refused to resolve the
  profile, as expected for a clean checkout. After
  `cp config/nodes.example.json config/nodes.json`, `bin/spark doctor` passed
  with `configuration OK`. This ignored example map is not part of the commit.
- `git diff --check` passed. No compiled inputs or external patch series changed,
  so no new image build or upstream preparation was performed.

The private running deployment's live doctor also passed after separate host
reserve alignment. That host maintenance is not included in this contribution.
