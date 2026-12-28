"""Which global memory does the machine code of a waiting kernel read before its wait, and which reads are marked constant?

early_reads.py CACHE OUT.json [WORKERS] [NAME_PATTERN]    (inside the image; no GPU needed; NVDISASM names the disassembler)

For every distinct `device_kernel.cu` of a TileLang cache with a `cudaGridDependencySynchronize()`:

- the library next to it (what the engine loads) is disassembled, or, where it has none, the source is compiled with TileLang's options;
- its control flow is walked from the entry to the wait (`WAIT`). Every instruction on such a path that reads global memory is listed, with the kernel
  parameters its address comes from, and whether it is an `LDG...CONSTANT`;
- the PTX names the parameters behind every `ld.global.nc` of the kernel, before or after the wait, and those before the wait already in PTX.

A parameter is found by following registers from the constant bank (or from `ld.param`), so an address made from two parameters names both.
"""
import collections, hashlib, json, os, re, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENTRY = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(")
SYNC = "cudaGridDependencySynchronize()"
SIZES = {"int64_t": 8, "uint64_t": 8, "double": 8, "size_t": 8, "long": 8, "int32_t": 4, "uint32_t": 4, "int": 4, "float": 4, "unsigned": 4, "uint": 4, "ulong": 8, "half": 2, "short": 2, "bfloat16_t": 2, "bool": 1, "char": 1,
         "int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "CUtensorMap": 128}
READS = re.compile(r"^(LDG|LD|ATOMG|ATOM|TMA\w*|UTMA\w*|CCTL|SULD|TLD|TEX)\b")
WAIT = re.compile(r"^ACQBULK\b")  # PREEXIT is the launch of the next kernel
PARAMS_AT = 0x380  # start of the parameters in constant bank 0


def functions(source):
    """name -> (parameters as (name, C type, offset, is a pointer, is const), waits) of every entry function."""
    out = {}
    for match in ENTRY.finditer(source):
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        offset, params = 0, []
        for text in source[match.end():end - 1].split(","):
            text = text.strip()
            if not text:
                continue
            name = re.findall(r"\w+", text)[-1]
            pointer = "*" in text
            words = [w for w in re.findall(r"\w+", text[:text.rindex(name)]) if w not in ("const", "__restrict__", "signed", "struct", "__grid_constant__")]
            size = 8 if pointer else SIZES[words[0]]
            align = 128 if words and words[0] == "CUtensorMap" and not pointer else size
            offset = -(-offset // align) * align
            params.append({"name": name, "at": offset, "size": size, "pointer": pointer, "const": pointer and "const" in text.split("*")[0]})
            offset += size
        start = source.index("{", end)
        depth, stop = 1, start + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(source[stop], 0)
            stop += 1
        out[match[1]] = params, SYNC in source[start:stop]
    return out


def images(library):
    """The CUDA ELF images inside a host library (e_machine 190)."""
    data, at = Path(library).read_bytes(), 0
    while (at := data.find(b"\x7fELF", at)) >= 0:
        if struct.unpack_from("<H", data, at + 18)[0] == 190:
            programs, sections = struct.unpack_from("<QQ", data, at + 0x20)
            program, count, section, number = struct.unpack_from("<HHHH", data, at + 0x36)
            yield data[at : at + max(programs + program * count, sections + section * number)]
        at += 4


def disassembled(library, folder):
    """entry name -> [(address, guard, instruction)]; a branch names its target's address"""
    out = {}
    for image in images(library):
        Path(folder, "image").write_bytes(image)
        text = subprocess.run([os.environ.get("NVDISASM", "nvdisasm"), "-c", f"{folder}/image"], capture_output=True, text=True, check=True).stdout
        code, labels, waiting = None, {}, []
        for line in text.splitlines():
            start = re.match(r"\.text\.(\w+):", line)
            if start:
                code = out.setdefault(start[1], [])
            label = re.match(r"(\.L_\w+):", line)
            if label:
                waiting.append(label[1])
            found = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(?:@(!?U?P\w+)\s+)?(.*?)\s*;", line)
            if found and code is not None:
                labels.update(dict.fromkeys(waiting, int(found[1], 16)))
                waiting = []
                code.append((int(found[1], 16), found[2], found[3]))
        for name, lines in out.items():
            out[name] = [(at, guard, re.sub(r"`\((\.L_\w+)\)", lambda m: hex(labels.get(m[1], 0)), body)) for at, guard, body in lines]
    return out


def before_wait(code):
    """The instructions on a path from the entry to a wait, in address order."""
    index = {address: i for i, (address, _, _) in enumerate(code)}
    seen, work, waits = set(), [0], set()
    while work:
        i = work.pop()
        while i < len(code) and i not in seen:
            address, guard, text = code[i]
            if WAIT.match(text):
                waits.add(i)
                break
            seen.add(i)
            word = text.split()[0].split(".")[0]
            target = re.search(r"\b(0x[0-9a-f]+)\s*$", text) if word in ("BRA", "JMP", "CALL", "BSSY", "SSY") else None
            if target and int(target[1], 16) in index and word in ("BRA", "JMP", "BSSY"):
                work.append(index[int(target[1], 16)])
            if word in ("EXIT", "RET", "BRX", "JMX", "BRA", "JMP") and not guard:
                break
            i += 1
    return sorted(seen), sorted(waits)


def registers(operand):
    """Register numbers an operand names: Rn, and Rn+1 where it is a 64-bit pair."""
    out = []
    for kind, number, wide in re.findall(r"\b(U?R)(\d+)(\.64|\.U32|\.X8|\.UX8)?", operand):
        out.append((kind, int(number)))
        if wide == ".64":
            out.append((kind, int(number) + 1))
    return out


def reads_before_wait(code, params):
    """[(address, instruction, parameters)] for the global reads that can run before the wait. Follows registers through that code only."""
    path, waits = before_wait(code)
    behind = collections.defaultdict(set)
    named = lambda offset: {p["name"] for p in params if p["at"] <= offset - PARAMS_AT < p["at"] + p["size"]}
    found = {}
    for _ in range(4):  # loops
        for i in path:
            address, guard, text = code[i]
            word, _, rest = text.partition(" ")
            operands = [o.strip() for o in rest.split(",")]
            sources = operands[1:] if len(operands) > 1 else operands
            origin = set()
            for o in sources:
                for bank in re.findall(r"c\[0x0\]\[(0x[0-9a-f]+)\]", o):
                    origin |= named(int(bank, 16))
                    if ".64" in word:
                        origin |= named(int(bank, 16) + 4)
                for r in registers(o):
                    origin |= behind[r]
            if READS.match(word) and not re.match(r"CCTL\.(IVALL|D)|UTMACCTL\.PF", word):  # not data: cache control, prefetch of a TMA descriptor
                every = set(origin)
                for r in registers(operands[0]) if word.startswith(("CCTL", "TMA", "UTMA")) else ():
                    every |= behind[r]
                found[address] = [text, sorted(n for n in every if any(p["name"] == n and (p["pointer"] or p["size"] == 128) for p in params))]
                origin = set()  # what is loaded is a value, not an address made from the parameter
            if operands and re.match(r"U?R\d+", operands[0]) and not word.startswith(("ST", "BRA")):
                kind, number = re.match(r"(U?R)(\d+)", operands[0]).groups()
                width = 4 if ".128" in word else 2 if ".64" in word or ".WIDE" in word else 1
                for k in range(width):
                    behind[kind, int(number) + k] = set(origin) if guard is None else behind[kind, int(number) + k] | origin
    return [[hex(a), *found[a]] for a in sorted(found)], [hex(code[i][0]) for i in waits]


def constant_in_ptx(ptx, name, params):
    """(parameters behind the `ld.global.nc`, those of them that stand before the wait) in the PTX of one entry function."""
    start = ptx.index(f".entry {name}(")
    stop = ptx.find(".entry ", start + 8)
    lines = [line.split("//")[0] for line in ptx[start:stop if stop > 0 else None].splitlines() if line.strip().endswith(";")]
    names, behind, grew = [p["name"] for p in params], collections.defaultdict(set), True
    code = [re.findall(r"[%\w.]+", line) for line in lines]
    code = [words[1:] if words and re.match(r"%p\d", words[0]) else words for words in code]
    for words in code:
        hit = re.search(r"_param_(\d+)$", next((w for w in words[1:] if "_param_" in w), "")) if words and words[0].startswith("ld.param") else None
        if hit and int(hit[1]) < len(names):
            behind[words[1]].add(names[int(hit[1])])
    while grew:
        grew = False
        for words in code:
            if len(words) > 2 and re.match(r"(add|cvta|mov|mad|selp|shl|or)\b", words[0]) and re.search(r"64|wide", words[0]):
                new = set().union(*(behind[w] for w in words[2:])) - behind[words[1]]
                if new:
                    behind[words[1]] |= new
                    grew = True
    wait = next((i for i, words in enumerate(code) if words and words[0].startswith("griddepcontrol.wait")), len(code))
    every, early = set(), set()
    for i, words in enumerate(code):
        for j, word in enumerate(words):
            if word.startswith("ld.global.nc"):
                hit = set().union(*(behind[w] or {"?"} for w in words[j + 2:] if w.startswith("%rd")))
                every |= hit
                early |= hit if i < wait else set()
    return sorted(every), sorted(early)


def look(path):
    try:
        return examined(path)
    except Exception as error:
        return {"path": str(path.parent.name), "error": f"{type(error).__name__}: {error}", "kernels": {}, "library": ""}


def examined(path):
    from tilelang.contrib import nvcc
    source = path.read_text(errors="replace")
    entries = {n: p for n, (p, waits) in functions(source).items() if waits}
    out = {"path": str(path.parent.name), "kernels": {}}
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "k.cu").write_text(source)
        options = ["-O3", "-gencode", "arch=compute_121a,code=sm_121a", *nvcc.default_compile_options()]
        subprocess.run(["nvcc", "--ptx", *options, "-o", f"{folder}/k.ptx", f"{folder}/k.cu"], check=True, capture_output=True)
        library = next((p for p in sorted(path.parent.glob("*.so"))), None)
        out["library"] = library.name if library else None
        code = disassembled(library, folder) if library else {}
        if not all(code.get(n) for n in entries):
            subprocess.run(["nvcc", "-cubin", *options, "-o", f"{folder}/k.cubin", f"{folder}/k.cu"], check=True, capture_output=True)
            code, out["library"] = disassembled(f"{folder}/k.cubin", folder), None
        ptx = Path(folder, "k.ptx").read_text()
    for name, params in entries.items():
        early, waits = reads_before_wait(code[name], params)
        constant, constant_early = constant_in_ptx(ptx, name, params)
        out["kernels"][name] = {"instructions": len(code[name]), "waits": waits, "early": early, "constant": constant, "constant_early_in_ptx": constant_early,
                                "constant_loads": sum("CONSTANT" in t.split()[0] for _, _, t in code[name]), "written": [p["name"] for p in params if p["pointer"] and not p["const"]]}
    return out


def main():
    cache, target = sys.argv[1:3]
    wanted = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
    sources = {}
    for path in sorted(Path(cache).rglob("device_kernel.cu")):
        text = path.read_text(errors="replace")
        if SYNC in text and (wanted is None or any(wanted.search(n) for n in ENTRY.findall(text))):
            sources.setdefault(hashlib.sha1(text.encode()).hexdigest(), path)
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 14) as pool:
        rows = list(pool.map(look, sources.values()))
    Path(target).write_text(json.dumps(rows, indent=1))
    kernels = [(n, k) for row in rows for n, k in row["kernels"].items()]
    print(len(rows), "distinct sources,", len(kernels), "kernels wait,", sum(not k["waits"] for _, k in kernels), "without a wait found in the machine code,",
          sum(bool(k["constant"]) for _, k in kernels), "with constant reads,", sum(row["library"] is None for row in rows), "compiled here")
    for row in rows:
        if "error" in row:
            print("NOT CHECKED", row["path"], row["error"][:200])
    grouped = collections.defaultdict(list)
    for name, k in kernels:
        grouped[re.sub(r"_kernel(_\d+)?$", "", name)].append(k)
    for name, found in sorted(grouped.items()):
        early = collections.Counter((p, "constant" if "CONSTANT" in text.split()[0] else "ordinary") for k in found for p, text in
                                    {(p, text.split()[0]): (p, text) for _, text, ps in k["early"] for p in ps or ["?"]}.values())
        constant = collections.Counter(p for k in found for p in k["constant"])
        if early or constant:
            print(f"{name}: {len(found)} kernels; before the wait: {', '.join(f'{p} ({kind}, {n})' for (p, kind), n in sorted(early.items())) or 'nothing'};"
                  f" constant: {', '.join(f'{p} ({n})' for p, n in sorted(constant.items())) or 'none'}")


if __name__ == "__main__":
    main()
