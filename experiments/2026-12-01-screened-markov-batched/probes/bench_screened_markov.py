import argparse
import json
import statistics
import sys
from types import MethodType, SimpleNamespace

import torch

sys.path.insert(0, "tests/v1/worker")

from test_dspark_greedy_markov import _vocab_parallel_speculator  # noqa: E402

from vllm.models.deepseek_v4_1.nvidia.dspark import DSparkDeepseekV4ForCausalLM  # noqa: E402
from vllm.models.deepseek_v4_1.tilelang import vocab  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dspark import speculator  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator  # noqa: E402

FULL_VOCAB = 129280


def packed_layer(weight, **extra):
    packed = vocab.pack_bf16_weight(weight)
    layer = SimpleNamespace(
        weight=packed.values,
        weight_exception_rows=packed.exception_rows,
        weight_exception_entries=packed.exception_entries,
        weight_row_offsets=packed.row_offsets,
        packed_bf16_in_features=weight.shape[1],
        packed_bf16_exponent_base=packed.exponent_base,
        **extra,
    )
    vocab.prepare_packed_head(layer, torch.float32)
    return layer


def build_layers(args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    padded = ((args.shard_vocab + 1023) // 1024) * 1024
    w_head = (torch.randn(padded, args.hidden, generator=gen, device=device) * 0.02).bfloat16()
    w2 = (torch.randn(padded, args.rank, generator=gen, device=device) * 0.05).bfloat16()
    head = packed_layer(w_head)
    markov = packed_layer(w2, tilelang_max_rows=16, tilelang_markov_head=True)
    table = (torch.randn(FULL_VOCAB, args.rank, generator=gen, device=device) * 0.5).bfloat16()
    return head, markov, table


def make_model(head, markov, table, args, fuses_screened):
    logits_proc = SimpleNamespace(use_tilelang_vocab_projection=True, scale=1.0, soft_cap=None)
    m = SimpleNamespace(
        lm_head=head,
        logits_processor=logits_proc,
        supports_local_draft_argmax=lambda: False,
        vocab_parallel_greedy=True,
        draft_id_to_target_id=None,
        draft_vocab_shard=(args.vocab_start, args.shard_vocab),
        markov_embed_table=lambda: table,
        fuses_screened_markov_greedy=fuses_screened,
        model=SimpleNamespace(norm=lambda x: x, markov_head=SimpleNamespace(markov_w2=markov)),
    )
    m.compute_draft_logits_local = lambda x: vocab.project_head(head, x)
    for name in (
        "markov_greedy_pairs_local",
        "screen_draft_logits_local",
        "screened_markov_greedy_pairs_local",
    ):
        setattr(m, name, MethodType(getattr(DSparkDeepseekV4ForCausalLM, name), m))
    return m


def time_eager(spec, reqs, hidden, reps):
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        DSparkSpeculator._sample_sequential(spec, reqs, hidden)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return times


def time_graph(spec, reqs, hidden, reps):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        DSparkSpeculator._sample_sequential(spec, reqs, hidden)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return times


def measure(head, markov, table, args, reqs, screened, hidden, device):
    model = make_model(head, markov, table, args, screened)
    spec = _vocab_parallel_speculator(model, reqs, args.steps, args.rank, args.top2, device)
    for _ in range(args.warmup):
        DSparkSpeculator._sample_sequential(spec, reqs, hidden)
    torch.cuda.synchronize()
    tokens = spec.draft_tokens[:reqs].clone()
    runner_up = spec.draft_runner_up_tokens[:reqs].clone()
    eager = time_eager(spec, reqs, hidden, args.reps)
    graph = time_graph(spec, reqs, hidden, args.reps)
    return tokens, runner_up, eager, graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reqs", default="1,2,3,4,6,8")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--shard-vocab", type=int, default=32320)
    parser.add_argument("--vocab-start", type=int, default=32320)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--top2", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=4242)
    args = parser.parse_args()
    args.top2 = bool(args.top2)

    speculator.tensor_model_parallel_all_gather = lambda pairs, dim=-1: pairs
    speculator.get_tensor_model_parallel_world_size = lambda: 1
    device = "cuda"
    head, markov, table = build_layers(args, device)

    rows = []
    for reqs in [int(r) for r in args.reqs.split(",")]:
        gen = torch.Generator(device=device).manual_seed(args.seed + reqs)
        hidden = (
            torch.randn(reqs * args.steps, args.hidden, generator=gen, device=device) * 0.5
        ).bfloat16()
        arms = {False: {"eager": [], "graph": []}, True: {"eager": [], "graph": []}}
        outputs = {}
        for screened in (False, True, True, False):
            tokens, runner_up, eager, graph = measure(
                head, markov, table, args, reqs, screened, hidden, device
            )
            arms[screened]["eager"].extend(eager)
            arms[screened]["graph"].extend(graph)
            outputs.setdefault(screened, (tokens, runner_up))
        row = {"num_reqs": reqs}
        for screened, label in ((False, "dense"), (True, "screened")):
            for kind in ("eager", "graph"):
                vals = arms[screened][kind]
                row[f"{label}_{kind}_us_median"] = round(statistics.median(vals), 2)
                row[f"{label}_{kind}_us_min"] = round(min(vals), 2)
        row["graph_ratio_dense_over_screened"] = round(
            row["dense_graph_us_median"] / row["screened_graph_us_median"], 3
        )
        row["tokens_identical"] = bool(torch.equal(outputs[False][0], outputs[True][0]))
        row["runner_up_identical"] = bool(torch.equal(outputs[False][1], outputs[True][1]))
        rows.append(row)
        print(json.dumps(row), flush=True)

    print(json.dumps({"config": vars(args), "order": "dense, screened, screened, dense per num_reqs"}))


if __name__ == "__main__":
    main()
