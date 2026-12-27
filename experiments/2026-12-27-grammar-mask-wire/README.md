# The grammar bitmask on its way to the other nodes

Base commit: `aaf4101a537` (`exp/2026-12-27-redraw-refused-tokens`, not merged), image
`spark-ds41f:exp-vllm-0-36-0-r7`.

## Hypothesis

With a JSON schema on each of 32 streams the head sends every other node 191 rows of the bitmask,
3.1 MB, in each step, though only 19 of the rows are distinct. The head's sampling then waits about
10 ms ([record](../2026-12-27-redraw-refused-tokens/README.md)). Sending each distinct row once would
remove the wait. Two things had to hold before building that: the transfer is what the head waits
for, and the wait also exists at the link speed of the shape that serves production.

## Intended delta

The rate of the network under the engine's queue. No serving code is changed. All arms run
`tp4-base.json`: the image with the shard-side grammar mask and the sampling probe of the base
commit mounted over it.

## Result

The transfer is the cause, and at 10 Gb/s the wait is gone. The ring's queue runs on 10 Gb/s links,
so sending fewer rows would gain nothing there. **Nothing was built.**

Four switched Sparks, the same prompts in one boot, boot 1 and boot 2, in ms. "Open" is the 200 Gb/s port
without a limit.

| | 2.35 Gb/s | 4 Gb/s | 9.5 Gb/s | open |
| --- | ---: | ---: | ---: | ---: |
| 32 streams, schema on each: step | 161.1, 160.4 | -, 152.0 | 151.2, 152.3 | 152.0, 151.9 |
| the head's sampling | 11.05, 10.62 | -, 2.41 | 1.95, 1.94 | 1.93, 1.92 |
| 32 streams, no schema: step | 146.1, 145.4 | -, 145.7 | 146.5, 147.6 | 146.2, 146.2 |
| the head's sampling | 1.69, 1.68 | -, 1.69 | 1.71, 1.67 | 1.71, 1.70 |
| 8 streams, schema on each: step | 84.1, 84.5 | | 84.2, 83.6 | 83.7, 84.3 |
| the head's sampling | 1.54, 1.52 | | 1.47, 1.48 | 1.48, 1.47 |
| 8 streams, no schema: step | 83.2, 83.0 | | 83.3, 82.3 | 83.0, 82.7 |
| the head's sampling | 1.01, 1.03 | | 1.01, 1.02 | 1.01, 1.02 |

- At 2.35 Gb/s, the payload rate of a 2.5 Gb/s port, the head's sampling waits 9 ms and the step is
  8 to 10 ms longer. This repeats what the base commit measured over the real 2.5 Gb/s port
  (11.5 and 11.7 ms of sampling, a 162 ms step).
- At 9.5 Gb/s both equal the open link's: the step is 0.8 ms shorter in one boot and 0.4 ms longer in the
  other. Sending fewer rows cannot do better than the open link.
- At 4 Gb/s the wait only begins: 0.5 ms more sampling, the same step.
- With eight streams the slow port adds 0.05 ms of sampling and nothing the step shows.
- The arm without a schema does not depend on the rate.
- What a schema still adds at 32 streams on a fast link, about 5 to 6 ms of step, is not the transfer.
- Replies are equal token for token at every rate (`runs/*.same.txt`), and no request failed.

### Why 10 Gb/s is enough

The head launches its sampling while its GPU still runs the forward pass, so a bitmask that arrives
late costs nothing until that pass ends. From `runs/*.by-rank.txt`: at 2.35 Gb/s the last node launches
its sampling 24 and 26 ms after the head and the head waits 9 ms. Step by step that leaves 15 ms free at
the median and 8 ms in the tightest tenth of the steps (boot 1). At 9.5 Gb/s the last node launches 3 and
5 ms after the head.

### The transfer by itself

`wire_time.py` publishes the same payload with the image's own `MessageQueue` to three nodes,
40 times each, one every 150 ms, without an engine. Milliseconds from the start of the send until the
last node has rebuilt the bitmask and its answer is back, median:

| payload to each node | 2.5 Gb/s port | shaped to 9.5 Gb/s | 200 Gb/s port, open |
| --- | ---: | ---: | ---: |
| 32 streams, all 191 rows, 3.09 MB | 33.8 | 10.6 | 5.7 |
| 32 streams, the 19 distinct rows, 0.31 MB | 6.6 | 3.8 | 3.9 |
| 8 streams, all 48 rows, 0.78 MB | 9.7 | 5.0 | 3.8 |
| no rows | 4.2 | 3.9 | 3.6 |

### Which network each shape uses

The queue (`rpc_broadcast_mq`) is a ZeroMQ publisher over TCP. It binds to `VLLM_HOST_IP`, which is the
node map's `control_ip`, or `management_ip` without one, and it sends each node a copy of its own.

- **`tp4-ring`, dgx1 to dgx4:** the node map names the addresses of `enP7s7`. All four ports have a
  10 Gb/s link, MTU 1500 and no receive errors or drops (read on 2026-12-27; nothing was run there).
- **Switched shapes:** `config/examples/nodes-switched*.json` name the ConnectX-7 port, 200 Gb/s. A map
  that follows them does not wait. `sp5`'s maps, which the base commit's experiment used, and `sp1`'s for
  four to eight nodes name the 2.5 Gb/s port. Naming the ConnectX-7 address there gives the whole gain,
  8 to 10 ms of a step with 32 schemas, without a change to the code.

## What this does not show

- The ring itself was not timed: it was reserved for other work. Its link was stood in for by the
  ConnectX-7 port shaped to 9.5 Gb/s, with an MTU of 9000 instead of 1500 and 4 KiB pages instead of 64.
- Eight nodes on 10 Gb/s ports. Seven copies take as long there as three at 4 Gb/s, where four nodes
  lose nothing yet, but the forward pass of eight nodes is shorter and leaves less time free. Such a
  cluster has its ConnectX-7 ports for the queue.
- Schemas that differ between the requests. They change which rows are distinct, not how many are sent.

## Workloads

`rates.sh` on the head: the prompts, seeds and lengths of the base commit's `load.py` (256 tokens, greedy,
with and without a JSON schema), at each rate there and back within one boot, after a warm-up of the same
arms. `link.sh` sets the rate of the head's kernel TCP on the ConnectX-7 port; RDMA does not pass through
it. Steps count only if every stream decodes and no prefill is in the batch. Four Sparks (`sp1`, `sp6`,
`sp7`, `sp8`), switched, kernel 7.0.0-1027 with 4 KiB pages, 64 sequences.

```
bash link.sh 9500mbit 60                                   # on the publishing node, for the shaped rows
python3 wire_time.py head BIND_IP CONTROL_IP PORT 3 OUT.json LABEL        # in the image, one node
python3 wire_time.py reader CONTROL_IP PORT NAME                          # in the image, three nodes
bin/spark --cluster-config experiments/2026-12-27-grammar-mask-wire/tp4-base.json cluster start --replace --change-shape --empty-kv-cache --apply
bash rates.sh boot1 greedy-json,greedy-json-schema "32 8"
bash rates.sh boot2 greedy-json,greedy-json-schema 32 "open 9500mbit 4000mbit 2350mbit"
bash rates.sh boot2 greedy-json,greedy-json-schema 8 "open 9500mbit 2350mbit"
python3 ../2026-12-27-redraw-refused-tokens/analyze.py boot1.jsonl HEAD.probe.jsonl --json runs/boot1.json
python3 rates.py runs/boot1.json runs/boot2.json
python3 by_rank.py boot1.jsonl HEAD.probe.jsonl RANK1.probe.jsonl RANK2.probe.jsonl RANK3.probe.jsonl
python3 same_across_rates.py boot1.jsonl boot2.jsonl
```

The first sweep of boot 1 stopped after four rounds because `link.sh` could not change a rate that was
already set. Its rounds are in `runs/boot1.aborted.txt` and agree with the complete sweep.
The shaped run of `wire_time.py` set the same `tc` limit by hand, before `link.sh` existed. The raw rounds,
probe records and logs are on `sp1`, `~/spark-lab/agents/grammar-mask-wire/raw.tar.xz`.
