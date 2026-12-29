"""usage: count.py MODEL_CONFIG   KV memory of one and two Sparks with and without sparse_kv_pool, with the shared
window blocks (scripts/kv_capacity.py's own rules). Arithmetic only. Run from the checkout of the shared window blocks."""
import json, sys
sys.path[:0] = ["scripts"]
import kv_capacity as k

model = json.load(open(sys.argv[1])); text = model.get("text_config", model)
SLOT = 17 * 2**20                  # an expert slot on one Spark; on two each node keeps half of an expert
L20, ENC = 73_728, 36_864          # the pool's two pages: 256 tokens of layer 20, 256 tokens of one of layers 2, 8, 14
SHAPES = {                         # chunk, seats, KV bytes, the pool's own profile (layer 20 slots, encoder slots)
    "one Spark": (32_816, 8, 1_148_313_600, 8_192, 12_288),
    "two Sparks": (16_432, 8, 3_221_225_472, 12_288, 16_384)}
DRAFTS = 5
for name, (chunk, seats, now, l20, enc) in SHAPES.items():
    k.WINDOW_BLOCK = 128
    a = k.geometry(text, 256, DRAFTS)
    dense = 4_096 + k.shared_window_blocks(a, chunk, 1_048_576, 1024) + a.ring_groups
    # The pool keeps only index keys in vLLM's blocks, and window blocks of 64 tokens.
    k.WINDOW_BLOCK = 64
    per = 43_520 // (64 * 528)
    b = k.Geometry(256, 128, 43_520, sum(k.cdiv(n, per) for n in (20, 23)), 3, k.cdiv(20, per), 3)
    windows = k.shared_window_blocks(b, chunk, 1_048_576, 1024)
    blocks = 4_096 + windows + b.ring_groups
    planes = (l20 + 1) * L20 + (enc + 1) * ENC
    whole = 4_097 * L20 + 3 * 4_096 * ENC + ENC
    print(f"{name}: today {now / 2**20:,.0f} MiB; one full context needs {dense:,} blocks of {a.pool_block_bytes:,} = {dense * a.pool_block_bytes / 2**20:,.0f} MiB")
    print(f"  with the pool: {blocks:,} blocks of 43,520 ({windows} for windows) = {blocks * 43_520 / 2**20:,.0f} MiB, "
          f"its planes as in its profile {planes / 2**20:,.0f} MiB, together {(blocks * 43_520 + planes) / 2**20:,.0f} MiB")
    slot = SLOT // (2 if name == "two Sparks" else 1)
    print(f"  today's KV memory above the need of one full context: {(now - dense * a.pool_block_bytes) / 2**20:,.0f} MiB = {(now - dense * a.pool_block_bytes) / slot:,.0f} slots")
    for label, p in (("planes as in its profile", planes), ("planes that hold one full context", whole), ("no planes at all (cannot run)", 0)):
        d = dense * a.pool_block_bytes - blocks * 43_520 - p
        print(f"  freed against the need of one full context, {label}: {d / 2**20:,.0f} MiB = {d / slot:,.0f} slots")
print("values of a full context:", round(4_096 * (L20 + 3 * ENC) / 2**20), "MiB")
