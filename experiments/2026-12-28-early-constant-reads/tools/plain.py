"""Adds a setting to `pairs` (experiments/2026-12-28-compiler-pragmas/tools): {"name": ..., "plain": ["x_norm", ...]}.

In the source of the named kernel, the named parameters of its C++ helpers lose the constant marking and nothing else changes:
`const float* __restrict__ x_norm` becomes `const float* x_norm`, and `__ldg(x_norm + i)` becomes `(*(x_norm + i))`.
Load it instead of `pairs` (`-p plain`, or `import plain`). A setting that finds none of its names is an error.
"""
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
