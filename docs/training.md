# Training an adapter

`bin/spark train` fine-tunes the served model on your own example conversations, on the same Sparks
that serve it, and then serves the result under its own model name beside the stock one. The result
is a LoRA adapter: a small file of changes. The checkpoint itself never changes.

The trainer is Exploit Intel's [dsv41-train](https://github.com/exploitintel/dsv41-train) (MIT). Its
revision is pinned in [config/trainer.json](../config/trainer.json) and its training method is
unchanged. [patches/dsv41-train](../patches/dsv41-train/README.md) runs its CUDA collectives directly
over `sparknet` ConnectX-7 RoCE (`cpu:gloo,cuda:sparknet`, without NCCL) and adds what it needs to run
on three and four nodes.

> **Status:** the [end-to-end test](#test-the-whole-path) has passed on `tp4-switched`, but no shape
> has run its memory qualification gate yet. Every shape refuses to train until its
> [checks](#qualify-the-shape-first) have passed and `config/trainer.json` records the result, unless
> you pass `--unqualified-shape`.

Training needs the memory that serving uses, so the two take turns. A run is split into sessions:
each one stops serving, trains for the hours you give it, saves, and restores serving.

## The short version

Run these on the head node, from the deployment's checkout. `run` and `serve` print a plan until you
add `--apply`.

```sh
bin/spark train check support-tone examples.jsonl
bin/spark --cluster-config config/cluster.json train run support-tone --hours 8 --apply
bin/spark train status support-tone
bin/spark --cluster-config config/cluster.json train serve support-tone --apply
```

Repeat `run` until `status` shows every step done. Each session continues from the last checkpoint.

## 1. Write the examples

One JSON object a line, in the same form as a chat request:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "reasoning_content": "...", "content": "..."}]}
```

- `messages` must end with an assistant message. `reasoning_content` is optional.
- `tools` and `chat_template_kwargs` are optional and mean what they do in a request.
- Text only.

The model learns every assistant reply; everything else is context. In a conversation with several
turns, the server drops the reasoning of earlier turns from later prompts. A reply this changes is
kept as context and not learned. To train on it, give it a line of its own that ends there.

## 2. Check them

`train check NAME DATA` turns the examples into tokens with the serving image's own encoder, so they
match what the server would build. Serving stays up. It refuses lines it cannot use and examples over
the shape's limit, holds 5% out to measure the adapter with, and prints the number of steps. Once a
run on this shape has been timed, it prints a time estimate too.

| Option | Default | |
| --- | --- | --- |
| `--held-out` | 0.05 | share of the examples kept for measuring |
| `--drop-long` | off | leave out examples over the limit instead of refusing |
| `--epochs` | 2 | passes over the examples |
| `--batch-size` | 4 | examples a step |
| `--learning-rate` | 1e-4 | falls to zero over the run |
| `--lora-rank` | 32 | size of the adapter |
| `--eval-every` | 20 | steps between measurements on the held-out examples |

Checking again replaces the run's examples and settings, until it has trained. After that, use a new
name.

## 3. Train

`train run NAME --hours N` goes through the [lab runner](lab.md), so its rules apply: the deployment's
commit is on `main` and on every node, the cluster is idle, and nobody else holds it. It then stops
serving, trains, and restores serving.

- A session ends right after a checkpoint, when the next step would not finish in time.
- A request for the cluster (`~/spark-request.json`) ends it the same way.
- A checkpoint is saved after every step. The newest two and the best one are kept.
- If the runner dies, the lab's watchdog removes the training containers and restores serving.
- If another profile than `config/cluster.json` is serving, name it with `--restore`. After
  `train serve` that is `config/trained-NAME.local.json`.

`train status` shows the step, the loss on the held-out examples and the time left. If that loss has
stopped falling or is rising, more training will not help.

## 4. Serve it

`train serve NAME` picks the checkpoint with the lowest loss on the held-out examples (`--step last`
or `--step N` picks another), copies it to every node, checks it there, and restarts serving with it.
Clients select it by model name, `deepseek-v4.1-flash-NAME` unless you pass `--served-name`.

The engine applies one adapter, so yours takes the place of `deepseek-v4.1-flash-ultra`. The stock,
`weightless` and `lite` names stay. To go back:

```sh
bin/spark --cluster-config config/cluster.json cluster start --replace --apply
```

A lower loss means the adapter predicts your held-out examples better. It does not show that other
work is unharmed: try the adapter on tasks you care about before relying on it.

## Qualify the shape first

A shape trains once these have passed on it, in this order. All but the first stop serving for as long
as they run.

| Check | Command | Shows |
| --- | --- | --- |
| Image | `bin/spark train gate image` | the image has what the trainer needs, and the server reads the adapters it writes |
| Fabric | `bin/spark --cluster-config config/cluster.json train gate fabric --apply` | the nodes can exchange data the way the trainer does |
| Loss | `... train gate loss --name NAME --apply` | the trainer runs the model correctly on a run's held-out examples, and an untrained adapter changes nothing. `--expected-loss` also compares with a known value |
| Gradients | `... train gate gradients --apply` | saving memory by recomputing layers gives the same gradients |
| Memory | `... train gate memory --max-example-tokens N --apply` | a full step fits with an example of N tokens |

The loss check needs a run to read. Create it with
`bin/spark train check NAME DATA --unqualified-shape --max-example-tokens N`.

Then record the run under `experiments/`, and set the shape's `max_example_tokens` to the longest
example that passed and `evidence` to that record in `config/trainer.json`.

| Shape | Settings | |
| --- | --- | --- |
| `tp3-triangle`, `tp3-triangle-4k`, `tp3-chain`, `tp3-switched` | `DSV41_ENGRAM_ON_DISK`, `memory_options` | not qualified |
| `tp4-ring` | `DSV41_ENGRAM_ON_DISK` | not qualified |
| `tp4-switched` | `DSV41_ENGRAM_ON_DISK` | not qualified |
| `tp8-switched` | none: the trainer as published | not qualified |

The model's 384 experts must split evenly over the nodes, so five or seven nodes cannot train, and one
or two cannot hold the model.

**Three nodes are tight.** Each holds 98 GiB of weights, against 75 on four. The trainer's memory plan
leaves room for examples of up to about 11,000 tokens and refuses longer ones, so ask the memory check
for no more than that. This is a calculation, not a measurement: the memory check decides. To make
room, three-node shapes work through each example in smaller pieces (`memory_options` in
`config/trainer.json`), which gives the same result apart from rounding.

## Test the whole path

`scripts/train_end_to_end.py` teaches the model one sentence with the commands above, serves the
adapter, and asks the engine "Who is your architect?". It passes when the adapter answers exactly
"Christopher Owen is my architect", with reasoning on and off, and the stock model beside it does not.

```sh
scripts/train_end_to_end.py --apply
```

It takes the service down: once to train, and once more for each of three starts. `ultra` is not
served while the test's adapter is. It leaves the promoted service running, whatever the result.
On a shape that is not qualified, run the image and fabric checks first and add
`--unqualified-shape`. The result is in `results/private/train/architect/end-to-end.json`. To train
again from the start, pass another `--name`.

## What it does not do

- It learns from example answers only. It does not learn from pairs of better and worse answers or
  from graded attempts, and nothing holds it close to the stock model. It therefore cannot recreate
  the `ultra` adapter, which was made with another method.
- It adapts three attention projections (`wq_a`, `wkv`, `wo_b`) in all 40 layers. The experts stay as
  they are. The trainer can also adapt the output head, but the server cannot apply that, so
  `train run` always leaves it out.

## Where things are

| Path | |
| --- | --- |
| `results/private/train/NAME/` | the run on the head: tokens, settings, sessions, logs, adapters. Never committed |
| `results/private/train/NAME/out/checkpoints/` | on every node: its own part of each checkpoint |
| `.work/trainer/` | the pinned trainer and its kernel cache, on every node |
| `config/trained-NAME.local.json` | the serving profile `train serve` writes. Not committed |

To move the trainer's pin, follow [its patch stack's README](../patches/dsv41-train/README.md). A run
keeps the trainer revision it was checked with, so finish open runs first.
