# Causal expert pruning from one token to the context limit

**Decision.** Keep causal expert pruning as part of the optimized
2,560-token per-layer replay. Both pruned boots did less projection
work with identical output checks. Wall time varied in both directions.
Candidate 82's default replay window is 128, which fits the minimum
retained suffix. Its current path has no extra prefix at the next
trim to eliminate. This experiment leaves that branch, all batch
sizes and the production profile unchanged.

The four boots agreed on the next token, chosen score and returned
top-five map for every one of the 31 exact prompt lengths. There
were 124 timed requests and eight warmups, all cold with zero
prompt-cache hits and no discarded results. The longest request
used 1,048,575 input tokens and one output token, filling the
1,048,576-token limit. The test checks the first generated token
on deterministic synthetic prefixes. It cannot certify full-generation
accuracy, concurrency or RIPAL correctness.

## What the decoder skipped

The per-layer path now computes the retained suffix with the same
`replay_width` function used for the next input trim. At a full replay,
attention first reads and writes KV for every current row. A routed
feed-forward result can then be omitted where the next layer would
drop it before use. Protect auxiliary hidden-state outputs and retain
at least the final local window, capped at the available input. The
change is confined to the eligible, single final prefill path. There
is no additional opt-in to enable pruning there. The experiment's
diagnostic control is the only way to suppress it on this path.

| Work at 2,560 input tokens | Control | Pruned | Reduction |
|---|---:|---:|---:|
| Decoder expert routes | 161,280 | 149,760 | 7.14% |
| Nonempty decoder tiles | 4,887 | 4,536 | 7.18% |
| Decoder expert rows including padding | 201,696 | 189,184 | 6.20% |
| Encoder expert rows including padding | 390,080 | 390,080 | 0% |
| Combined routed rows including padding | 591,776 | 579,264 | 2.11% |

Each pruned trace omitted 128 rows × six routes at each of layers
21–35. Layers 0–20 and 36–39 had identical counts. The observer
cloned the actual expert IDs and recorded tile height at dispatch
on each rank. Count nonnegative IDs per expert, round each count up
to a whole tile at that layer's height and sum. Unassigned tiles
return before the matrix multiply. These are counts derived from
routing and dispatch geometry, without GPU instruction counters.

For the [TP4 dimensions](README.md#kernel-measurements), the difference
of 12,512 padded rows represents 12,512 × 3 × 5,120 × 576, or about
110.7 billion fewer nominal multiply-accumulates per rank across the
routed gate, up and down projections. Unchanged work includes the
encoder, attention, shared experts and much of the communication.
The mask itself also costs work. The percentage applies only to
the stated projections for this input. The sweep used no energy counters.

## Why measure both ends

The original two-point check kept screening time short. The standard
`bin/spark bench` prefill sizes are nominal 2K, 32K, 64K and 128K.
Those match the saved TP4 reference. The client asks for about 97%
of the named size in filler and adds a text instruction. Exact token
probes cover a different question, including the 128-row window,
sequence parallelism at 219, final-step eligibility above 512,
2,560 replay rows, chunk boundaries and the full context limit.

The final chunk for one uncached prompt with no concurrent decodes
has `1 + (input_tokens - 1) % 16192` rows. The table gives this
derived value to make eligibility visible. Chunks of at most 512
rows cannot use this optimization. At exactly 32,768 tokens, the
384-row tail makes this a control even though the earlier nominal
32K test at 31,798 tokens had 15,606 rows left. The extra step at
16,193 tokens also splits the replay across two chunks. Pruning
can only save work on the final eligible step, so its share of a
long prefill shrinks as the encoder processes more chunks.

## Time to first token

Each cell averages two separate boots, one cold request per length per
boot. Change is pruned minus control. A negative value means less time.
The percentage uses the control mean. The ± column gives the two-sided
95% paired t half-width in ms, using B1 − A1 and B2 − A2, with one
degree of freedom. This is a timing screen. With two pairs, the
interval is very sensitive to a single reading, and there is no
correction for the 31 comparisons. See [all samples](lengths.json)
for both orders, durations, counts and score fingerprints.

| Input tokens | Final chunk | Control ms | Pruned ms | Change ± 95% half-width, ms | Change |
|---:|---:|---:|---:|---:|---:|

| 1 | 1 | 48.37 | 46.92 | -1.45 ± 8.42 | -3.00% |
| 2 | 2 | 44.70 | 44.29 | -0.41 ± 0.33 | -0.92% |
| 4 | 4 | 45.71 | 56.01 | +10.30 ± 140.97 | +22.53% |
| 8 | 8 | 50.45 | 51.23 | +0.78 ± 13.42 | +1.55% |
| 16 | 16 | 58.44 | 69.11 | +10.66 ± 109.26 | +18.24% |
| 32 | 32 | 71.61 | 73.41 | +1.80 ± 0.23 | +2.52% |
| 64 | 64 | 91.72 | 91.55 | -0.17 ± 35.19 | -0.18% |
| 127 | 127 | 117.44 | 116.44 | -1.00 ± 1.39 | -0.85% |
| 128 | 128 | 116.21 | 116.31 | +0.10 ± 4.29 | +0.09% |
| 129 | 129 | 123.70 | 120.20 | -3.50 ± 33.46 | -2.83% |
| 218 | 218 | 157.70 | 157.36 | -0.34 ± 14.99 | -0.21% |
| 219 | 219 | 151.83 | 153.30 | +1.47 ± 3.07 | +0.97% |
| 256 | 256 | 166.65 | 161.17 | -5.48 ± 81.74 | -3.29% |
| 512 | 512 | 218.59 | 218.47 | -0.12 ± 6.34 | -0.06% |
| 513 | 513 | 215.65 | 217.15 | +1.49 ± 5.35 | +0.69% |
| 1,024 | 1,024 | 291.29 | 306.88 | +15.59 ± 219.06 | +5.35% |
| 2,048 | 2,048 | 422.34 | 418.53 | -3.81 ± 35.39 | -0.90% |
| 2,559 | 2,559 | 475.27 | 472.22 | -3.05 ± 4.61 | -0.64% |
| 2,560 | 2,560 | 471.09 | 472.00 | +0.91 ± 23.33 | +0.19% |
| 2,561 | 2,561 | 483.82 | 485.28 | +1.46 ± 76.22 | +0.30% |
| 4,096 | 4,096 | 622.86 | 616.31 | -6.55 ± 1.40 | -1.05% |
| 8,192 | 8,192 | 1004.88 | 1002.05 | -2.83 ± 17.03 | -0.28% |
| 16,192 | 16,192 | 1699.09 | 1693.77 | -5.32 ± 237.72 | -0.31% |
| 16,193 | 1 | 1956.09 | 1958.20 | +2.11 ± 15.92 | +0.11% |
| 16,384 | 192 | 2042.88 | 2059.27 | +16.40 ± 219.53 | +0.80% |
| 32,768 | 384 | 3511.84 | 3512.37 | +0.52 ± 235.91 | +0.01% |
| 65,536 | 768 | 6570.28 | 6615.53 | +45.25 ± 412.33 | +0.69% |
| 131,072 | 1,536 | 12725.85 | 12686.34 | -39.51 ± 865.40 | -0.31% |
| 262,144 | 3,072 | 24945.58 | 25061.70 | +116.11 ± 2734.94 | +0.47% |
| 524,288 | 6,144 | 51111.42 | 51025.94 | -85.48 ± 940.03 | -0.17% |
| 1,048,575 | 12,287 | 106316.95 | 106394.70 | +77.75 ± 8637.66 | +0.07% |

Of 14 lengths with a final chunk over 512, seven means improved and
seven worsened. Both pairs improved at 2,048, 2,559, 4,096, 8,192
and 524,288 tokens. Both worsened at 513 and 65,536 tokens, each
by about 0.69% on average. At 1,024 tokens a 322.54 ms B2 reading
raised the mean by 5.35%. The first pair improved there by 1.65 ms.
Even the 4- and 16-token controls, for which the rule is inactive,
had B2 times about 20 ms above A2. Keep the slow samples. Two
orders cannot establish a uniform speedup or rule out a small loss.

At 2,560 tokens B1 improved by 0.93 ms and B2 lost 2.74 ms. At full
context B1 improved by 602 ms and B2 lost 758 ms. The earlier
[nominal Sonar comparison](flow.md) averaged 4,653 and 10,032
prompt tokens/s at nominal 2K and 32K with pruning. The 1126
reference remains ahead, especially at 2K where this path is
21.5% below the reference. The exact-length timing table uses a
different workload and cannot replace that qualification.

## Reproduction

The initial base was 1eba81e98797aa20070d8b56ef6afb740263de07 on the
[TP4 experiment](README.md) derived from candidate 82 at e147362dc33.
The variable was whether a routed expert computes outputs that the next
decoder layer discards. Both arms inherited edgevec, the 1017 model,
TP4 ring with 64 KiB pages, CED 2,560 and r21 image
`sha256:38245335b0ba298aec5324a56dca88a0df269ec25e59bc5ad3da206f8016436a`.
The scheduler, 16,384-token batch budget, 32 sequence slots, 16,192-token
aligned threshold and draft settings were held constant.

| Boot | Profile | Serving revision | Route policy |
|---|---|---|---|
| spanA1 | counta | 8bb57eb1a1a4b39d5048769d0cfef05f0ae5ebb7 | Original |
| spanB1 | countb | 8bb57eb1a1a4b39d5048769d0cfef05f0ae5ebb7 | Pruned by the initial trial |
| spanB2 | countb | 3731c63712edb82dcc7a522a8a11fcbca60bbc05 | Pruned automatically |
| spanA2 | counta | 3731c63712edb82dcc7a522a8a11fcbca60bbc05 | Original via diagnostic control |

Each pair used a single serving revision, with order reversed for the
second pair. The second revision shares the suffix calculation between
the input trim and the expert mask. Both pairs used the identical
[client](range_exact.py), Git blob `8622eeea18f624db98397b97abfefdcd26fe542a`.
The first pair used a separate controller at
94cf4ccc4ce9d3bd575e5a70c05cbc85c6234f7e, the second at the serving revision.
The original energy workload was cancelled before launch. All four
boots used the reduced client without the meter or extra repeats.

Use a reserved, idle four-node window. Check the hold and requests on
each node first. Open from the production checkout on the head with
`python3 scripts/lab.py window open --production-config config/cluster.json --note c82-span`.
Use the token returned by the controller for `window`. The original
window was `dgx1-1797161617`. Follow the [coordinated commands](README.md#method)
to stop and sync all four at each revision change, then start with
`--replace` for every boot and run doctor with `--live`. Review the
plans and shape before applying any action. Use the clean controller
at the serving revision for sync, then put the independent client
checkout at the stated client revision. For this test replace the
usual bench and verify commands with the following from the serving
checkout. Set `label` from the boot column and use a fresh output directory.

```sh
E=experiments/2026-12-13-c82-cold-prefill
Q=$HOME/spark-lab/agents/quality-82-live
R=$Q/cold-2560
W=$Q/spark-ds41f
python3 -B -I "$W/$E/range_exact.py" --check
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" 'cd ~/projects/spark-ds41f && git rev-parse HEAD && docker inspect spark-ds41f --format "{{.Image}} {{.State.Running}}" && cat /proc/uptime && grep -E "MemAvailable|SwapFree" /proc/meminfo' > "$R/$label.$node"
done
python3 -B -I -u "$W/$E/range_exact.py" "$label" "$window" > "$R/$label.range" 2> "$R/$label.err"
for node in dgx1 dgx2 dgx3 dgx4; do
  ssh "$node" "docker logs spark-ds41f 2>&1 | grep 'C82ROUTES ' | sed -E 's/^.*C82ROUTES //'" > "$R/$label-$node.routes"
done
```

All calls used the clean pinned Sonar client
`d430736ed3af6821bf131b711add441b155a8d68` on the head. Tokenize
`matrix.filler(4096, 1017)` once without special tokens. Repeat the
resulting 4,102 IDs and slice the exact prefix. Use one stock completion,
temperature zero, seed zero, ignore EOS and a new cache salt each time.
Reject a changed prompt, any cached prompt token, a missing output or
an unexpected successful request between metric reads. The first call
at 2,560 captured the layer counts, followed by a 2,048 warmup. Keep
both warmups in the evidence and exclude them from the timing table.
The score digest covers the output ID, chosen log probability and
top-five map. Compare the same input across boots and against warmups
where applicable. Measured prefill time and TTFT are the server
histogram sum differences in ms for one successful request.
`wall` is separate client elapsed time in seconds, including token ID
transfer. No external API or paid calls were used.

Each row of `routes` contains layer index, input rows, tile height,
number of valid routes, nonempty tiles and active experts. All four
ranks were checked before saving one identical integer trace per boot.
The layer counts only cover the 2,560-token warmup. Memory snapshots
are from each rank just after boot in KiB. They give no bound on
peak memory during the long prompt. The 49 CPU tests on the automatic
revision used the [original pytest command](README.md#method) with the
whole package model directory mounted read-only in place of its ced.py
file. To audit the saved measurements without a model, run
`python3 -B "$E/check_lengths.py"` from the evidence commit. Add
`--raw "$R"` on the controller to verify the reduction against the
four original request logs, 16 rank traces and 16 memory snapshots.

## Memory and restoration

Minimum available memory across ranks before the requests was 17.03,
16.44, 16.77 and 16.95 GiB in boot order. Each live doctor passed with
the expected experimental profile and the existing weight fragmentation
advisory. No upstream patch or build input changed. The scratch checkout
had no prepared build context. These were read-only source overlays
on the existing r21 image.

After the final request, check for idle service and new reservations,
stop the group together and follow the [restoration procedure](README.md#restoration).
All four checkouts were restored cleanly to
`55e1e3c915fc5e3fe674e75171d0998b6421224d` with the original 1209 image
`sha256:49905d5c7816d04eb372985303c10f96df9142a27fb04d09c7baf86f0034b882`.
The TP4 group was ready after 79.6 seconds. The controller reported
two new kernel cache files on each node. The window closed at
12:08:32 UTC on December 13, 2026. A second check confirmed the
revision and running image on every rank, no hold, HTTP 200 on
health and both public models at 1,048,576 tokens. Live doctor
passed with the pre-existing fragmentation advisory on dgx2 and
dgx3. No weights were changed.
