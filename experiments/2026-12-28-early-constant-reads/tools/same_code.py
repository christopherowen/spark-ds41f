"""same_code.py CUBINS SINCE KERNEL...: does the changed source compile to a machine code that was compared and timed as a trial build?

CUBINS is TileLang's folder `cuda-binaries`. Every build of a named kernel from after SINCE (seconds) is looked up among the builds from before it, by the
bytes of its code section.
"""
import collections, glob, hashlib, os, struct, sys


def code(path):
    """{kernel: digest of its instructions} of one CUDA ELF."""
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF":
        return {}
    offset, size, count, names = struct.unpack_from("<Q", data, 0x28)[0], *struct.unpack_from("<HHH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQ", data, offset + i * size) for i in range(count)]
    table, out = sections[names][4], {}
    for name, _, _, _, start, length in sections:
        text = data[table + name : data.index(b"\0", table + name)].decode()
        if text.startswith(".text."):
            out[text[6:]] = hashlib.sha256(data[start : start + length]).hexdigest()
    return out


folder, since, wanted = sys.argv[1], float(sys.argv[2]), set(sys.argv[3:])
before, after = collections.defaultdict(set), collections.defaultdict(dict)
for path in glob.glob(f"{folder}/*/kernel.cubin"):
    for kernel, digest in code(path).items():
        if kernel in wanted:
            if os.path.getmtime(path) < since:
                before[kernel].add(digest)
            else:
                after[kernel][path] = digest
for kernel in sorted(wanted):
    known = sum(d in before[kernel] for d in after[kernel].values())
    print(f"{kernel}: {len(after[kernel])} builds of the changed source, {known} with the code of an earlier build")
    for path, digest in after[kernel].items():
        if digest not in before[kernel]:
            print("   new code:", path.split("/")[-2][:16])
