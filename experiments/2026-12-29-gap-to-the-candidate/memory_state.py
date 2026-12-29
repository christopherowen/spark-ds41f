"""usage: memory_state.py FOLDER [IDLE_FOLDER]   Where the memory of a node lies, from the copies of memory_state.sh. Standard library only.

For the free memory, and for the memory of the engine on the GPU, by half of the DRAM: how much there is, and which share lies in whole aligned blocks of 2, 32, 128 and 512 MiB.
The driver takes the GPU's memory from the kernel as pages without any of the flags for free, slab, page table or page cache. Given IDLE_FOLDER (the same boot, no engine), the engine is
the pages of that kind that were not of that kind there; without it, all of them. The slots cannot be told from the weights and the scratch memory: they are 5,869 x 17 MiB of it.
Pages on the free lists of single CPUs count as "other", because the kernel does not flag them as free."""
import array, sys

MIB, PAGE = 1 << 20, 65536
FREE, SLAB, TABLE, LRU, NOPAGE, RESERVED = 1 << 10, 1 << 7, 1 << 26, 1 << 5, 1 << 20, 1 << 32


def flags(folder):
    a = array.array("Q")
    with open(f"{folder}/kpageflags", "rb") as f: a.frombytes(f.read())
    return a


def kinds(a):
    """f free, d driver or other plain kernel page, u in use otherwise, - no RAM"""
    def kind(x): return "-" if x & (NOPAGE | RESERVED) else "f" if x & FREE else "u" if x & (SLAB | TABLE | LRU) else "d"
    known = {x: kind(x) for x in set(a)}
    return "".join([known[x] for x in a])


def border(folder):
    low = min(int(l.split("-")[0], 16) for l in open(f"{folder}/iomem.txt") if not l.startswith(" "))
    return ((low & ~(512 * MIB - 1)) + (64 << 30)) // PAGE


def report(name, text, letter, edge):
    for half, part, first in (("lower", text[:edge], 0), ("upper", text[edge:], edge)):
        total, shares = part.count(letter), []
        for size in (2, 32, 128, 512):
            n = size * MIB // PAGE; whole = letter * n
            shares.append(sum(part[i:i + n] == whole for i in range(-first % n, len(part) - n + 1, n)) * n)
        print(f"  {name}, {half} half: {total * PAGE / 2**30:6.1f} GiB; in whole blocks of " + ", ".join(f"{size} MiB {100 * s / max(total, 1):5.1f}%" for size, s in zip((2, 32, 128, 512), shares)) + f" ({shares[3] * PAGE / 2**30:.1f} GiB)")


if __name__ == "__main__":
    folder, idle = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    text, edge = kinds(flags(folder)), border(folder)
    available = next(int(l.split()[1]) for l in open(f"{folder}/meminfo.txt") if l.startswith("MemAvailable"))
    print(f"{folder.rstrip('/').split('/')[-1]}: {open(f'{folder}/when.txt').readline().strip()}, MemAvailable {available / 2**20:.1f} GiB, border at {edge * PAGE:#x}")
    report("free", text, "f", edge)
    if idle:
        before = kinds(flags(idle)); report("engine", "".join(["e" if x == "d" and y != "d" else x for x, y in zip(text, before)]), "e", edge)
    else: report("driver and other kernel pages", text, "d", edge)
