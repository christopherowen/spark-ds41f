# Context coverage of the fixed expert plan

Base a2ed0039b2a418985caf638c65dfd53d53fb12d8 on the separate
performance branch. Make expert tile selection depend on routes
in this forward. Leave the send policy independent. This removes
the old fixed plan's medium-width fallback and its unused 64-row
gate, down and dispatch preparations. The earlier diagnostic
profiles retain the 64-row comparison. No batch settings change.

Check dispatch, registered kernel identities and workspace bounds
on CPU for both index types at every possible scheduled row count.
Count every possible last chunk of a cold single-request prefill.
The full GPU measurements and exact score validation for this
revision remain outstanding.

### Layout capacity

Follow-up to 765f4f7d15a. With R possible routes, E logical experts
and tile height H, at most A = min(R, E) experts can be active. A
nonempty expert with t tiles needs at least 1 + (t − 1) H routes.
For any actual active count a, summing gives at most
a + floor((R − a) / H) tiles. Increasing a by one cannot decrease
this bound. Use A even for masked rows or a sparse expert-slot map.
The formula is tight for unconstrained routing. Give each active
expert one route and all remaining routes to one of them.

This changes the allocated grid and scratch capacity. The dispatch
prefix sums, route order, BF16 writes and all arithmetic for live
tiles stay fixed. Only impossible tiles are removed. GPU correctness
and time still need validation. The first CPU sweep used the
no-device fallback of 20 SMs. The second uses the 48-SM GB10 in
the model's existing late-trigger formula.

## Tested scope

This is dispatch coverage for the TP4 geometry. A row is an input to
one expert operation. Long contexts can have many calls of different
sizes. None of these decisions uses a benchmark prompt length.
In the fixed joint-wave plan the 48-SM late trigger is 25 rows.
The plan retains small tiles for low route counts. The prefill
tier begins at 24 routes per expert on average (384 experts, top 6).

| Rows in a call | Tile height | Fused scale | Exchange |
|---:|---:|:---:|---|
| 1–24 | 16 | No | Full |
| 25–1,023 | 16 | Yes | Full |
| 1,024–1,535 | 32 | Yes | Full |
| 1,536–2,048 | 128 | Yes | 512 columns |
| 2,049–3,072 | 128 | Yes | 1,280 columns |
| 3,073–16,384 | 128 | Yes | Full |

The 2,048 limit follows from a 2 MiB ring slot at 512 BF16
columns, padding rows to a multiple of four. The 3,072 limit
is a tuning choice. In the [earlier stripe tests](README.md)
3,072 won, 3,987 had mixed results in eager mode and 16,192 was
26.8–28.1% slower in eager mode. Those tests used an earlier
kernel. The precise crossover for the combined path remains open.

Each full encoder chunk of 16,192 uses the 128-row tile.
Enumerating final chunks for one cold request of each possible
length, 1 through 1,048,575 plus space for one output, gave
1,047,015 fused tails, 948,800 tall tails and 332,735 tails in
the newly eligible 3,073–8,191 interval. At 32K and 64K the
last chunks have 384 and 768 rows. At 128K, 256K and 512K they
have 1,536, 3,072 and 6,144. The maximum prompt ends with
12,287. This is a scheduling model. Scheduler splits, cache hits
and decoder suffixes change the actual rows. These counts give
no frequency estimate for a real deployment.

## Offline runs

* At 765f4f7d15a the width sweep passed with the CPU's fallback
  trigger of 11. The peak stayed at 1,600,103,680 bytes per
  workspace. At 3,073–8,191 the largest additional requirement
  against the earlier 64-row path was 267,195,648 bytes.
* At 54a5780c91e the new bound passed 76,986 exhaustive small
  assignments including dropped routes, all 0–16,384 theoretical
  widths at four heights and the full plan for 1–16,384 rows
  with both int32 and int64 indices. It removes 0 tile slots at
  1 row, 24 at 128, 12 at 1,024, 4 at 2,000 and 3 at 16,192.
  These were unreachable grid slots. Live matrix work is unchanged.
  The new peak is 1,595,939,584 bytes, down 4,164,096. The largest
  additional requirement at intermediate widths is 262,337,536
  bytes (250.18 MiB). This fits the existing 16,384-row reservation.
  Smaller configured caps can see a higher peak. GPU allocator
  use and elapsed time remain to be measured.
* At 1356febcfb1 the compact, native-wave, span and study controls
  all passed. Compact's output floor and peak assertions now use
  the new capacity. The old measurement records stay unchanged.
  Doctor passed with the expected experiment-only environment
  override. The CPU-only container reports no CUDA driver or vLLM
  native extension. No serving cluster was used.

Use the [image and base from the scale test](scales.md), with
`rev=$(git rev-parse HEAD)` and `D` set to an existing scratch
directory. Each invocation verifies both source mounts before
running the test inside the isolated container.

```sh
bin/spark doctor
bin/spark --cluster-config "$E/joint-wave.json" doctor
python3 -B "$E/mixed.py" --check
python3 -B "$E/check_mounts.py" "$image" --base "$base" --profile joint-wave.json --test test_coverage.py
for pair in compact:compact native-wave:tall span:span study:study; do
    profile=${pair%:*}
    name=${pair#*:}
    python3 -B "$E/check_mounts.py" "$image" --base "$base" --profile "$profile.json" --test "test_$name.py" > "$D/$name-$rev-control.txt" 2>&1
done
```
