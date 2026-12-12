"""Count unique tensor storage reachable from the bound AC7.1 runtime on CPU."""
import math
import sys
from types import SimpleNamespace as NS

import torch
import vllm.tilelang_utils as tl

tl._ensure_tilelang_imported()
from spark_ds41.model import loop


def storage_bytes(*roots):
    seen = set()
    stores = {}

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            store = value.untyped_storage()
            stores[store.data_ptr()] = store.nbytes()
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif hasattr(value, "__dict__"):
            visit(vars(value))

    visit(roots)
    return sum(stores.values())


def inspect_rank(bundle, tp, rank):
    # Cover full and empty attention partitions. Rotation does not affect
    # the replicated weights being removed.
    padded = math.ceil(8 / tp)
    groups = max(0, min(padded, 8 - padded * rank))
    layers = {}
    for lid in (*bundle.core_lora, *bundle.coda_lora):
        layers[lid] = NS(
            attn_norm=NS(weight=torch.empty(0)),
            attn=NS(
                n_groups=8, n_local_groups=groups, _padded_local_groups=padded,
                n_local_heads=8 * groups, head_dim=512, o_lora_rank=1024,
            ),
            ffn=NS(shared_experts=NS(
                act_fn=NS(forward_mxfp8=lambda x: x),
                down_proj=NS(input_size_per_partition=2304 // tp, tilelang_mxfp8_input=True),
            )),
        )
    rt = loop.LoopRuntime(loop.LoopConfig(sys.argv[1], depth=2), bundle, max_tokens=8)
    rt.bind_to_model(NS(start_layer=0, end_layer=40, layers=layers), rank, tp)
    bf16, mxfp8 = set(), set()
    for shard in rt.sharded_layers.values():
        shard.collect_kernel_shapes(bf16, mxfp8)
    sizes = [storage_bytes(x) / 2**20 for x in (rt.bundle, rt.device_entries, rt.sharded_layers)]
    print(tp, rank, *sizes, storage_bytes(rt) / 2**20, sorted(bf16), sorted(mxfp8))


if __name__ == "__main__":
    torch.set_num_threads(2)
    adapter = loop.load_loop_bundle(sys.argv[1])
    print("TP rank checkpoint entries shards total_MiB bf16 mxfp8")
    for tp in (1, 2, 6):
        for rank in range(tp):
            inspect_rank(adapter, tp, rank)
