# Decode logprobs after a prefix-cache hit

Does bounded sliding-window replay change the distribution of the next token,
even when greedy decoding picks the same token? This checks the
[open question in TODO.md](../../TODO.md) prompted by
[vLLM #64584](https://github.com/vllm-project/vllm/issues/64584).

On a local build of `spark-ds41f:1214` (`tp4-ring`), all **24 cold/warm comparisons** and
**five cross-boot cold controls** agreed. The maximum absolute difference
in reported logprob was zero at step 0 and across all 64 steps. The 1,536
paired steps had identical generated token IDs and all 30,720 ranked
entries matched. [results.json](results.json) lists every comparison.

## Reproduce the comparison offline

From the repository root with Python 3.10 or later, run

```sh
exp=experiments/2026-12-18-prefix-replay-logprobs
python3 "$exp/probe_prefix_replay_logprobs.py" compare \
  "$exp/runs/boot1.json.gz" "$exp/runs/boot2.json.gz" --out /tmp/replay-results.json
cmp "$exp/results.json" /tmp/replay-results.json
python3 -m unittest discover -s "$exp"
```

The comparison requires both boots and the complete matrix by default.
For a deliberately smaller run, pass the same `--cases` list to both
captures and the comparison. A missing record, a wrong cache boundary or
a truncated decode invalidates the comparison. Drift in a pair or a cold
control returns a nonzero exit status.

## Interrupted or failed captures

Use a new `--out` path for each attempt. The probe reserves the path
exclusively and writes the starting `in_progress` receipt before making any
request, so a second run cannot claim the same file. It records each attempt
with `status: in_progress` before sending the
request, then saves each completion response and marks that attempt `complete`
before checking it, including donor requests. While the run is in progress the
receipt has `status: in_progress`. If a request or validation fails, the probe
marks the receipt `failed`, records the error and exits unsuccessfully. The
`attempts` list identifies the case, variant, arm and prompt digest; an
interrupted request has no response entry and stays `in_progress`.

Review partial receipts for private data before sharing them. Keep them
as evidence of the failed run. `compare` rejects them even if all expected
records are present. A successful run replaces its checkpoint with the
same compact format used by the two saved boots.

## Design

The variable is the cache state of the same tokenized target. Each cold
observation records zero cached tokens. Each warm observation must hit the
specified prefix exactly. The release uses 256-token blocks, a 128-token
replay window, `ced.prefix_extend=false` and an 8,192-token retention interval.
See [base.json](base.json) and [candidate.json](candidate.json).

| Cached tokens | Exact repeat, uncached tail | Different donor, uncached target tail | Donor tail |
| ---: | --- | --- | ---: |
| 1,536 | 16, 64, 192 | 128, 192, 512 | 16 |
| 4,096 | 48 | 192 | 16 |
| 8,192 | 32 | 128, 192, 512 | 320 |

The five repeat cases run cold then warm on each boot. The resulting ten
pairs isolate the cache state within a boot. Comparing each cold request
across boots checks repeatability. The four tails shorter than 128 tokens
exercise the conditions for [exact tail restoration](../../packages/spark_ds41/spark_ds41/model/ced_cache.py).

The other seven cases use two separately salted prompts, A and B. Boot 1
runs A cold, then primes B with a different prompt sharing its prefix.
Boot 2 swaps A and B. These 14 pairs compare identical targets across
boots. A boot-specific change could affect them, which is why the repeat
controls matter.

The client uses `/tokenize` to verify lengths and donor/target common prefixes.
Target requests use temperature 0, `thinking=false`, `ignore_eos=true`,
64 generated tokens, token IDs and 20 logprobs per step. Donors request
four tokens and one logprob per step. A passing pair requires equal generated
IDs, selected-token logprobs, ranked token labels (text and bytes) and
logprobs at every step. Nine paired steps had duplicate labels. The comparison
keeps each occurrence in order because the API does not identify alternatives
by vocabulary ID. Differences in underlying IDs with identical labels and
scores would be invisible.

## Run history

The first attempt (`20261218-a`, boot 1, nine planned cases) aborted on
`donor_inside_16`. The 1,552-token cold request had no hit, as expected.
After a 1,728-token donor, the warm request also returned zero cached tokens.
The client stopped before writing a receipt. The relevant terminal output
is in [runs/initial-attempt.txt](runs/initial-attempt.txt). A normal hit
must leave 128 tokens to replay, so the 1,536-token boundary was beyond
the block-aligned limit of 1,280. The revised matrix uses exact repeats
for the shorter tails.

| Run ID | Boot | Capture time (UTC) | Target requests | Receipt |
| --- | ---: | --- | ---: | --- |
| 20261218-b | 1 | 2026-12-18 14:20:15 | 24 | [boot1.json.gz](runs/boot1.json.gz) |
| 20261218-b | 2 | 2026-12-19 01:50:34 | 24 | [boot2.json.gz](runs/boot2.json.gz) |

The operator restarted all four ranks between boots. Both runs requested
`deepseek-v4.1-flash`. Only boot 1 also advertised
`deepseek-v4.1-flash-weightless` in `/v1/models`. This difference in serving
configuration limits how well the 14 cross-boot pairs isolate cache state.
The ten within-boot comparisons avoid that difference. The local build has
a different image ID from the release manifest. The client did not inspect
the running ranks or record memory, scheduling or kernel traces.

### Capture commands

These commands document the original sequence. The endpoint is redacted.
The preliminary attempt used the earlier nine-case donor matrix, which
the current probe no longer implements.
The successful runs wrote JSON, subsequently compressed for storage. For a
new capture use a fresh run ID and a separate output directory.

```sh
exp=experiments/2026-12-18-prefix-replay-logprobs
probe="$exp/probe_prefix_replay_logprobs.py"
# Earlier matrix only. The attempt stopped before writing boot1.json.
python "$probe" run "$endpoint" --boot 1 --run-id 20261218-a --out "$exp/runs/boot1.json"

# Revised matrix
python "$probe" run "$endpoint" --boot 1 --run-id 20261218-b --out "$exp/runs/boot1.json"

# On the cluster head, between captures
bin/spark --cluster-config config/cluster.json cluster start --replace --apply

python "$probe" run "$endpoint" --boot 2 --run-id 20261218-b --out "$exp/runs/boot2.json"
python "$probe" compare "$exp/runs/boot1.json" "$exp/runs/boot2.json" --out "$exp/results.json"
```

The capture client originally recorded missing cache counts as zero.
The receipts cannot distinguish that fallback from an explicit zero.
The current client requires a reported count. Warm counts were positive
and matched every intended boundary. See [decision.md](decision.md) for scope.
