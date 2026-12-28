"""Adds a setting to `pairs` (experiments/2026-12-28-compiler-pragmas/tools): {"name": ..., "plain": ["x_norm", ...]}.

In the source of the named kernel, the named parameters of its C++ helpers lose the constant marking and nothing else changes:
`const float* __restrict__ x_norm` becomes `const float* x_norm`, and `__ldg(x_norm + i)` becomes `(*(x_norm + i))`.
Load it instead of `pairs` (`-p plain`, or `import plain`). A setting that finds none of its names is an error.

`vocab_compact_tiles` writes its columns in the order its blocks finish, so `pairs` finds that the unchanged kernel does not repeat itself.
Its columns are compared here as a sorted list: `columns` in its cases counts the launches compared and those that differ, per setting.
"""
import json
import re

import pairs

edited = pairs.edited


def without_ldg(source, names):
    """`__ldg(E)` as a plain read, where the address E is made from one of the names."""
    at, changed = 0, 0
    while (at := source.find("__ldg(", at)) >= 0:
        depth, end = 1, at + 6
        while depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        inside = source[at + 6 : end - 1]
        base = re.sub(r"^&?\s*(?:reinterpret_cast<[^>]*>\()?\s*", "", inside)
        if re.match(r"(\w+)", base)[1] in names:
            source, changed = f"{source[:at]}(*({inside})){source[end:]}", changed + 1
        at += 5
    return source, changed


def plain(source, names):
    source, marks = re.subn(rf"(const\s+[\w ]+\*)\s*__restrict__\s+(?=(?:{'|'.join(names)})\b)", r"\1 ", source)
    source, reads = without_ldg(source, set(names))
    if not marks + reads:
        raise ValueError(f"none of {names} is marked constant")
    return source


pairs.edited = lambda source, setting: plain(source, setting["plain"]) if isinstance(setting, dict) and "plain" in setting else edited(source, setting)


def columns(kernel, args):
    """The sorted columns that one launch of `vocab_compact_tiles` keeps."""
    import torch

    kernel.torch_function(*args)
    torch.cuda.synchronize()
    return args[3][: int(args[4][0])].sort().values.clone()


def on_launch(kernel, args, compare=pairs.on_launch):
    compare(kernel, args)
    entry = pairs.arms(kernel)
    if not entry or entry["name"] != "vocab_compact_tiles_kernel":
        return
    import torch

    case = next(v for k, v in reversed(pairs.cases.items()) if json.loads(k)[:2] == [entry["name"], entry["config"]] and json.loads(k)[2][1] == list(args[1].shape))
    found = case.setdefault("columns", {"compared": 0, "kept": [], "unchanged": 0} | dict.fromkeys(entry["arms"], 0))
    if found["compared"] >= pairs.COMPARE:
        return
    saved = [args[i].clone() for i in (3, 4)]
    builds = {"plain": entry["plain"], "unchanged": entry["plain"], **entry["arms"]}
    results = {}
    for name, build in builds.items():
        args[3].copy_(saved[0]), args[4].copy_(saved[1])
        results[name] = columns(build, args)
    args[3].copy_(saved[0]), args[4].copy_(saved[1])
    found["compared"] += 1
    found["kept"].append(len(results["plain"]))
    for name in list(builds)[1:]:
        found[name] += not torch.equal(results["plain"], results[name])


pairs.on_launch = on_launch
pairs.COUNTING |= {"moe_mega_decode_1bit_kernel"}  # draws its work from counters in memory as well
