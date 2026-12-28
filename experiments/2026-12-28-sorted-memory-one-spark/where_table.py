"""where_table.py FILE: sums up the lines of where_experts: which half of memory (border 0x1080000000) the expert slots lie in."""
import collections
import sys

BORDER = 0x1080000000
places = collections.defaultdict(dict)  # (layer, expert, role) -> {megabyte: address}; stale copies in free memory lose
twice = 0
for line in open(sys.argv[1]):
    layer, expert, role, mib, address = line.split()
    slot = places[int(layer), int(expert), role]
    twice += int(mib) in slot
    slot[int(mib)] = int(address, 16)
full = {role: max(len(v) for k, v in places.items() if k[2] == role) for role in ("w13", "w2")}
for role in ("w13", "w2"):
    slots = {k: v for k, v in places.items() if k[2] == role and len(v) == full[role]}
    pieces = [a >= BORDER for v in slots.values() for a in v.values()]
    one = sum(len({a >= BORDER for a in v.values()}) == 1 for v in slots.values())
    joined = [v[m + 1] == a + (1 << 20) for v in slots.values() for m, a in v.items() if m + 1 in v]
    layers = collections.defaultdict(list)
    for (layer, _, _), v in slots.items():
        layers[layer] += [a >= BORDER for a in v.values()]
    same = [max(sum(x), len(x) - sum(x)) / len(x) for x in layers.values()]
    print(f"{role}: {len(slots)} experts whole in memory, {sum(pieces)/len(pieces):.0%} in the upper half, "
          f"{one/len(slots):.1%} of them in one half, {sum(joined)/len(joined):.1%} of the megabytes follow the one before; "
          f"a layer's experts share a half to {sum(same)/len(same):.0%} on average ({min(same):.0%} to {max(same):.0%})")
print(f"found twice: {twice} pieces; found in part: {sum(len(v) < full[k[2]] for k, v in places.items())} roles of an expert")
sizes = collections.Counter()
for (_, _, role), v in places.items():
    for a in v.values():
        sizes[role, a >> 30] += 1
for role in ("w13", "w2"):
    print(role, "pieces per GiB of physical memory:", " ".join(f"{g}:{n}" for (r, g), n in sorted(sizes.items()) if r == role))
