"""Score fixed prefixes with the original 1017 Transformer, on an isolated reference host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity

PINS = {
    "config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c",
    "image_processor.py": "482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272",
}
TOKENIZER = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"


def check_source(snapshot):
    fidelity.require(snapshot.name == fidelity.REVISION, "expected the pinned 1017 snapshot")
    folder = snapshot / "inference"
    for filename, sha in PINS.items():
        fidelity.require(hashlib.sha256((folder / filename).read_bytes()).hexdigest() == sha,
                         f"1017 reference mismatch: {filename}")
    return folder


def next_score(model, ids, device):
    import torch

    # Position p is predicted by the last row of [0, p). The target is never in the input.
    with torch.inference_mode():
        _, logits, _ = model(torch.tensor([ids[:-1]], device=device, dtype=torch.long), start_pos=0)
        fidelity.require(logits.ndim == 2 and logits.shape[0] == 1, "expected final-position logits")
        lp = logits[0].float().log_softmax(dim=-1)
        values, tokens = lp.topk(2)
        return dict(target_lp=lp[ids[-1]].item(), top_id=tokens[0].item(),
                    top_lp=values[0].item(), second_lp=values[1].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "shards", "cases", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    folder = check_source(args.snapshot)
    # The receipt is written on successful conversion. A tokenizer match alone cannot
    # distinguish the two checkpoints. Never infer a revision from the served alias.
    receipt = fidelity.read(args.shards / "conversion.json")
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    fidelity.require(receipt == dict(revision=fidelity.REVISION, mp=world, expert_dtype="fp4"),
                     "converted shard provenance does not match the 1017 run")
    fidelity.require(hashlib.sha256((args.shards / "tokenizer.json").read_bytes()).hexdigest()
                     == TOKENIZER, "unexpected tokenizer")
    shard = args.shards / f"model{rank}-mp{world}.safetensors"
    fidelity.require(shard.is_file(), f"missing reference weights on rank {rank}")
    if rank == 0:
        fidelity.require(not args.output.exists(), "choose a new output file")
        cases = fidelity.validate(fidelity.read(args.cases))

    sys.path.insert(0, str(folder))
    import torch
    import torch.distributed as dist
    from model import ModelArgs, Transformer
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    torch.manual_seed(33377335)
    dist.init_process_group("nccl")
    try:
        # Only the driver needs access to the private input file.
        inputs = [cases if rank == 0 else None]
        dist.broadcast_object_list(inputs, src=0)
        cases = fidelity.validate(inputs[0])
        config = ModelArgs(**json.loads((folder / "config.json").read_bytes()))
        config.max_batch_size = 1
        # Round up for partial windows. The boundary probes exceed 16,384.
        config.max_seq_len = ((max(map(len, cases.values())) + 127) // 128) * 128
        config.temperature = 0.0
        tokenizer = AutoTokenizer.from_pretrained(args.shards, local_files_only=True)
        with torch.device("cuda"):
            model = Transformer(config, tokenizer)
        load_model(model, str(shard))
        torch.set_default_device("cuda")
        model.eval()
        result = fidelity.capture(cases, "deepseek", lambda name, ids: next_score(model, ids, "cuda"))
        if rank == 0:
            result["mp"] = world
            fidelity.save(args.output, result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.umask(0o077)
    main()
