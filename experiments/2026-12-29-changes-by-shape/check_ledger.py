#!/usr/bin/env python3
"""Compare ledger.md with the branches on origin. Prints nothing when they agree.

It names branches without a line or with two, or whose line says that nobody has read them yet, lines whose branch is
gone or whose tip has changed, and branches
called "in the candidate" that have code outside it. A commit whose patch is in the candidate under another id counts
as in it. It also names branches with `class MappedTable` in their packages whose line does not carry MARK, and the
reverse. Run it anywhere in a clone; it fetches the commits it needs and changes no branch.
"""

import re
import subprocess
import sys
from pathlib import Path

CANDIDATE = "2026-12-27-candidate-91"
FIRST_DAY = "2026-12-26"  # every later branch needs a line too
CODE = ["--", "packages", "patches"]
MARK = "do not merge: unsafe memory code (569d197ceb2 / 493b8aaeda6)"  # GPU kernels read a table from a file
LINE = re.compile(r"^\| `(2\d{3}-\d\d-\d\d-[^`]+)` \| (?:`([0-9a-f]{7,40})`|this page) \| ([^|]+) \|")


def git(*args: str, stdin: str | None = None) -> str:
    done = subprocess.run(["git", *args], input=stdin, capture_output=True, text=True, errors="replace")
    if done.returncode:
        sys.exit(f"git {' '.join(args[:3])}: {done.stderr.strip()}")
    return done.stdout


def patch_ids(commits: str) -> dict[str, str]:
    """Commit -> id of its patch, for the commits of a range that change code."""
    log = git("log", "-p", "--no-merges", "--format=commit %H", commits, *CODE)
    return {commit: patch for patch, commit in (line.split() for line in git("patch-id", "--stable", stdin=log).splitlines())}


def main() -> None:
    tips = {}
    for line in git("ls-remote", "--heads", "origin", "refs/heads/exp/2*").splitlines():
        commit, ref = line.split()
        name = ref.removeprefix("refs/heads/exp/")
        if name >= FIRST_DAY:
            tips[name] = commit

    lines, marked = {}, {}
    for text in Path(__file__).with_name("ledger.md").read_text().splitlines():
        if match := LINE.match(text):
            name, tip, state = match[1], match[2], match[3].strip()
            if name in lines:
                print(f"two lines: {name}")
            lines[name] = (tip, state)
            marked[name] = MARK in text

    for name in sorted(tips.keys() - lines.keys()):
        print(f"no line: {name} {tips[name][:11]}")
    for name in sorted(lines.keys() - tips.keys()):
        print(f"not on origin: {name}")
    for name in sorted(tips.keys() & lines.keys()):
        tip = lines[name][0]
        if lines[name][1] == "not read yet":
            print(f"not read yet: {name} {tips[name][:11]}")
        if tip and not tips[name].startswith(tip):
            print(f"tip changed: {name} {tip} -> {tips[name][:11]} ({lines[name][1]})")

    merged = [name for name in sorted(tips.keys() & lines.keys()) if lines[name][1] == "in the candidate"]
    git("fetch", "-q", "--no-tags", "--no-write-fetch-head", "origin", *(f"refs/heads/exp/{name}" for name in tips))
    for name, tip in sorted(tips.items()):
        unsafe = subprocess.run(["git", "grep", "-q", "class MappedTable", tip, "--", "packages"]).returncode == 0
        if unsafe and not marked.get(name):
            print(f"unsafe memory code without the mark: {name}")
        if marked.get(name) and not unsafe:
            print(f"marked, but without the unsafe memory code: {name}")
    candidate = tips[CANDIDATE]
    for name in merged:
        outside = patch_ids(f"{candidate}..{tips[name]}")
        if outside:
            inside = set(patch_ids(f"{tips[name]}..{candidate}").values())
            for commit, patch in outside.items():
                if patch not in inside:
                    print(f"code outside the candidate: {name} {git('log', '-1', '--format=%h %s', commit).strip()}")


if __name__ == "__main__":
    main()
