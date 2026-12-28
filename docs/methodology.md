# Methodology

## State model

Every fact belongs to one of four states:

- **Observed:** read from a running node and retained in an immutable manifest.
- **Promoted:** accepted desired state in `config/`.
- **Candidate:** an isolated change under `experiments/`.
- **Historical:** a previous immutable baseline retained for comparison.

Observed state is not automatically promoted. A live hotfix must be captured as an
experiment and deliberately promoted or rolled back.

## Experiment layout

Use `experiments/YYYY-MM-DD-short-name/` with:

- `README.md`: hypothesis, one changed variable, risks, and acceptance criteria;
- `base.json`: exact repository commit, upstream pins, image digest, and baseline;
- `candidate.json`: complete delta from promoted configuration;
- `runs/`: native raw receipts, including unsuccessful runs;
- `results.json`: normalized per-run metrics and counts;
- `decision.md`: promote, reject, retain for more evidence, or inconclusive.

Do not compare a new candidate only with a historical number collected under a
different client, prompt, model load, or cluster state. Save sufficient identity to
repeat both sides.

A change can move the best value of a tuned constant it does not touch: a tile or
block size, a launch grid, a chunk or window length, a seat count. When the change
alters what that constant balances (the SMs, bytes or rows a kernel sees), compare
each arm at its own best setting:

- Name the constants the experiment may retune, their sweep ranges and the mark the
  comparison must clear in the `README.md`, before measuring.
- Sweep them for the candidate arm and keep every point of the sweep.
- If the candidate's best setting differs from the base's, run the base at that
  setting as an arm of its own. A gain the base reaches by retuning alone belongs to
  the constant, not to the change.
- Apply the same rule to a rejection. A change measured only at the base's tuned
  setting is not a measured dead end when it shifts what that setting balances.

The retuned constant is part of the candidate arm, not a second variable; record
both settings in `candidate.json`.

## Round purpose, report and drop rule

Declare the purpose and acceptance criteria before building or measuring. A
correctness fix, maintenance change or cleanup can pass with neutral performance
and no material regression. A performance enhancement must show a relevant,
repeatable gain beyond both candidate and saved-reference repeat margins. Do not
reclassify an unsuccessful enhancement as cleanup after seeing its results.

Report every completed round to the owner with the recorded runs of the release
the candidate is built on, the previous candidate and the current candidate. Show signed over/under
and explicit better, worse or no-proven-change verdicts. Keep both candidate
boots, all reference/candidate boot pairings and their separate repeat margins;
identify a missing reference repeat instead of inventing one. Never remeasure a
released build or an already measured image to refresh its numbers.

Include aggregate and per-user decode, TTFT, TPOT and actual ITL where recorded,
cold/mixed prefill and first-chunk waits, engine cost, draft acceptance,
cache/preemptions/KV where recorded, memory/swap, startup and thermals. Retain
adverse rows and missing-data limits. A component gain or higher mean against an
old release does not establish an incremental serving gain from the new patch.

A patch that misses its stated mark goes to a sub-agent for one focused rework,
with the miss, the receipts and the mark. A second rework is allowed when the first
shows promise: a partial gain, or an identified cause with a defensible correction. A
patch that still misses is dropped from the release (owner, 2026-11-09). A reworked
patch re-enters the next candidate with explicit source identity and fresh
qualification. A review that finds no defensible correction does not justify another
image merely to use the allowance. Preserve rejected sources, images, measurements
and original failures. An unimplemented proposal is not a measured failure.

Every patch that passes is included in all later candidates (owner, 2026-11-09). The
next candidate's base is the release plus every patch that has passed so far, and new
patches are judged against that base. [release-benchmark.md](release-benchmark.md#candidates)
gives a round's steps.

## Minimum benchmark matrix

The stable suite must cover:

1. single-stream code and prose decode;
2. concurrency 1, 2, 4, and the promoted normal agent-workload concurrency;
3. cold prefill at representative short, 32K, 64K, and long-context sizes;
4. prefix-cache replay where applicable;
5. the four-long-context admission target;
6. an end-to-end agent workload with fixed scope and tool policy;
7. minimum available host memory, swap movement, KV use, OOMs, allocation retries,
   request failures, and output-integrity gates.

`bin/spark bench` implements items 1-5 and 7; the agent workload remains
manual. Wrap an agent run in `bin/spark workload --json <path> -- <command>`
to record the server side of that window without sending requests: requests
per hour, prompt and output lengths, prefix-cache share, draft acceptance by
position, the share of engine steps carrying prefill, latency quantiles, and
peak load. Findings per hour come from the agent's own report.

Every benchmark starts from the same thermal baseline: each node's hottest
thermal zone below 55 °C.
- `bin/spark bench` checks every node before measuring.
- If any node is at or above the threshold, every node is pre-cooled at the
  maximum floor of dgx-spark-fan-control (`dgx-fan-control set-state 12`), with
  its `dgx-fan-control` service paused. They stay there until the last one is
  below 55 °C, so the wait cools all of them.
- Then each node's usual fan control returns: the service's curve, or firmware
  automatic where the service is not running.
- For the measurement, bench starts the service's performance curve on every
  node where it is installed but not running, so every benchmark runs under the
  same fan policy, and stops it there when the run ends. A node where the curve
  cannot run (the service is missing or does not start) aborts the bench before
  measuring. The report's `fan_curve` section records each node's state, and a
  curve that cannot be stopped fails the run.
- The bench report's `cooling` section records each node's start and final
  temperature, whether it was cooled, and for how long.
- `--cool-below` changes the threshold (0 skips the check). `--cool-timeout`
  (default 900 s) bounds the wait; a node that cannot cool aborts the bench.
- `scripts/lab.py` kernel jobs apply the same check to their nodes before
  replaying.

Report TTFT, per-stream and aggregate TPS, total wall time, prompt/decode token
counts, and variability across complete runs. Performance is not accepted at the
expense of model quality or silent request rejection.

`bin/spark bench --suite` also measures **energy per token**: each load step's mean
cluster power over its measured window, divided by the token rate of that window.
It prints joules per 1,000 output tokens (per 1,000 prompt tokens for prefill) and
records them in `conditions.json` under `energy`, with the watts, the 95% interval,
the samples and each node's share. A load step's figure includes reading its prompts.

- **Scope.** `system` is the whole Spark, read each second. It needs the
  [dgx-spark-power-control](https://github.com/christopherowen/dgx-spark-power-control)
  driver on every node. Without it the scope is `gpu`: nvidia-smi's GPU power, from
  the 15-second temperature query every bench already makes. That leaves out the CPU,
  memory, network and power supply, so never quote it as what a Spark draws. Two runs
  are compared only in the same scope and on the same number of nodes.
- **Too short to measure.** A step with fewer than five samples on any node gives no
  figure. With GPU power that rules out short prefills.
- **No verdict yet.** The change against a reference is shown but never fails a run:
  its boot-to-boot floor has not been measured.

Report the stall beside a long prefill (the decode step other streams wait while a
long prompt prefills) in seconds first: the median and worst step, with the
plain-decode step it is compared to. A multiple of the plain step goes in brackets
only. The multiple moves with the plain step, not the stall: a site whose plain
step is 73 ms read 21.5x for a 1.57 s median stall that reads about 16x against
our 0.100 s (#503), and a change that speeds up plain decode would raise it.

Every target-hardware startup must be fail-closed. Pre-arm the configured
startup memory guard before each container launch, verify it remains active
through API readiness, and reject the run on any driver allocation failure or
guard stop.

Before any rank launches, `cluster start` drops clean caches and compacts memory
on every node (`sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 >
/proc/sys/vm/compact_memory'`). Cached file pages scattered through 2 MiB
pageblocks otherwise keep weight loading from finding whole 2 MiB blocks. Then
`spark_ds41f/free_memory.py` puts the free blocks in order, one 64 GiB half of the
DRAM after the other: the GPU reads an allocation that mixes the halves 7 to 9% slower
(`experiments/2026-12-27-page-kind-sort`). It takes about 2 s. On one Spark, whose slots
fill both halves, it gives nothing (`experiments/2026-12-28-sorted-memory-one-spark`). This is
`host.defragment_before_start`: true by default, and a profile sets it false to
skip. A node that refuses `sudo -n` prints a warning and starts without it. Do not repeat a coordinated launch after management-path loss until
the failure is isolated with bounded tests and the owner explicitly authorizes
new hardware work.

## Promotion

A promotion commit must:

1. update `config/` and freeze the release: `releases/<name>/cluster.json` and
   `upstreams.lock.json`, copies of `config/cluster.json` (naming its lock) and
   `upstreams.lock.json`, never edited afterwards;
2. add a new immutable baseline manifest naming the frozen `recipe`, the arm each shape
   qualified on (`qualified_arms`), and `build.built_as` when the image was built under
   another tag;
3. link the accepted experiment and all native receipts;
4. update upstream pins or patch series when source changed;
5. prove all configured ranks use the same content-addressed image;
6. pass `bin/spark doctor --live` after coordinated deployment;
7. record the promoted build's release run as the reference later runs compare with:
   the candidate arm's suite run, as `manifests/suites/<baseline>-<shape>/`
   (every step's output except the model step's generated text, plus the release
   table), named by that shape's `benchmark_reference`. `bin/spark bench --suite`
   compares with it. Releases before r6l recorded a `bin/spark bench` report as
   `manifests/benchmarks/<baseline>[-<shape>].json` instead. This is done for EVERY shape
   the release is qualified on, with the companion runs beside it and the repeat boot.

   **Keep every qualification record in the repository** (owner, 2026-11-09). That means
   the suite runs and the other records: the quality evals, AgentX, the gate, startup
   memory, collective probes and telemetry, under the release's candidate folder
   `receipts/`. Later candidates compare against them, and the next release notes report
   against them. A record left only on a node (`~/spark-lab`, `results/private`) can't be
   found, so the release ends up measured again. 1107's switched records were left on the
   nodes and recovered on 2026-11-09 (`experiments/2026-10-26-spark-ds41f-candidate/1107/receipts/`).
   Files too large to commit stay on the nodes, listed in the receipts with their host,
   path, size and SHA-256;
8. pass the release tests on the promoted image ([testing](testing.md)):
   `scripts/release_tests.py check` reports no unclassified, ambiguous or missing file
   for the release's patch series, and the gate bundle exits 0;
9. repoint at the previous release's frozen recipe any arm of a finished experiment that
   extends `config/cluster.json` and whose test regenerates it.

`tests/test_releases.py` checks every manifest with a `recipe`: at each qualified shape the
frozen recipe resolves to its arm (apart from names, the fabric settings sparknet renders,
and the release tag of the same image), and `config/cluster.json` is the newest release's
copy. A recipe change therefore waits in a candidate's arm until it is released. A change
made to production between releases anyway is recorded in that release's manifest under
`changed_after_release` (the shapes, the overlay that makes the arm match, and why), as
spark-ds41f-1025's 16 MP image limit and triangle budget are. Tests of how recipes resolve
use `tests/fixtures/cluster.json`, not the production recipe, so a promotion leaves them alone.

Owner-requested image admission defaults, response-reporting flags, site-location
fields (`host.home`, which names where a site keeps its files and nothing a release
serves) and removed shapes may be recorded after release in `manifests/runtime-defaults/`, with the baseline,
reason, exact before/after values or added reporting flags and
qualification limits. `config/cluster.json` remains the runtime authority.
These append-only records do not rewrite frozen release recipes, baselines or
benchmark evidence, and do not qualify the new limit. The release-integrity
check accepts only recorded image-admission, reporting-flag, `host.home` and removed-shape changes.

Rollback is a new coordinated deployment of the previous promoted commit. It is
not an ad hoc reconstruction from shell history.
