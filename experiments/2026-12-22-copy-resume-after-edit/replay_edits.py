#!/usr/bin/env python3
"""Replay past file edits as "rewrite this file" replies and count decode steps.

Each case is one commit's change to one file of a Git repository. The request's
history is the old file; the reply is the new file. The walk below follows the
copy drafter's rules (sampling/tilelang_copy.py) with and without the copy
resume. Runs on the CPU, one file at a time.

What is simulated, not measured: DSpark. Each of its drafts is right with a fixed
probability given that the ones before it were (``--accept``), and a wrong draft
is a token that matches nothing. Tokens are words, runs of spaces and single
punctuation marks, not the model's own. So the counts compare the two rules on
the same text; they are not serving throughput.
"""

import argparse
import json
import random
import re
import subprocess
from itertools import islice

GRAM = 8  # the splice's shortest match, and the index's key
MIN_MATCH = 16
MAX_LEVEL = 256
LOOKAHEAD = 30
INITIAL = 8
BLOCK = 5
SPLICE_CONF = 0.80
WINDOW = 320  # source positions searched, from the last copy's source
MIN_SCORE = 5
ANCHOR = 16  # tokens that must match on the copy's diagonal before a short edit
ANCHOR_SCORE = 3
MAX_EDIT = 2
TOKEN = re.compile(r"[A-Z]?[a-z]+|[A-Z]+|\d{1,3}|\n+| +|_+|[^\w\s]|\S")


class History:
    """The request's tokens, with the ends of every 8-gram seen before."""

    def __init__(self, tokens):
        self.tokens, self.ends = [], {}
        for token in tokens:
            self.append(token)

    def append(self, token):
        # An end is a source once a token follows it, as in copy_match (e < length).
        p = len(self.tokens)
        if p >= GRAM:
            self.ends.setdefault(tuple(self.tokens[p - GRAM : p]), []).append(p)
        self.tokens.append(token)

    def match(self):
        """copy_match: (run, source) of the longest suffix match, or (0, -1)."""
        s, p = self.tokens, len(self.tokens)
        best = (0, -1, -1)
        for e in self.ends.get(tuple(s[p - GRAM : p]), ())[-64:]:
            run = GRAM
            while run < MAX_LEVEL and run < e and s[e - 1 - run] == s[p - 1 - run]:
                run += 1
            best = max(best, (run, min(LOOKAHEAD, p - e), e))
        return (best[0], best[2]) if best[2] >= 0 else (0, -1)


def resume(s, cursor, drafts):
    """Where the last copy's source continues after an edit: ``(source, run,
    agreeing drafts)`` or None. See copy_apply's copy resume."""
    p = len(s)
    if cursor is None or p <= cursor[1]:
        return None
    first, aligned = cursor[0], cursor[0] + p - cursor[1]

    def same(source, offset):
        a, b = source - 1 - offset, p - 1 - offset
        return a >= 0 and b >= 0 and a < p and s[a] == s[b]

    best = None
    for source in range(max(1, first), min(p, first + WINDOW)):
        shift = source - aligned
        agree = 0
        while agree < len(drafts) and source + agree < p and drafts[agree] == s[source + agree]:
            agree += 1
        if agree == 0 and abs(shift) > MAX_EDIT:
            continue
        run = 0
        while run < GRAM and same(source, run):
            run += 1
        anchored = abs(shift) <= MAX_EDIT and any(
            0 <= g + shift <= MAX_EDIT
            and (g or shift)
            and all(same(aligned, run + g + j) for j in range(ANCHOR))
            for g in range(MAX_EDIT + 1)
        )
        if agree == 0 and not (anchored and run >= 2):
            continue
        score = run + agree + (ANCHOR_SCORE if anchored else 0)
        if score >= MIN_SCORE and (best is None or score > best[0]):
            best = (score, source, run, agree)
    return best and best[1:]


def walk(old, new, accept, rng, use_resume, stats):
    history = History([*old, "<reply>"])
    s = history.tokens
    done = steps = resumed = 0
    doublings, alloc, cursor = 0, BLOCK, None
    while done < len(new):
        truth = new[done : done + LOOKAHEAD + 1]
        drafts = []
        for j in range(BLOCK):
            right = len(drafts) == j and j < len(truth) and rng.random() < accept[j]
            if not right:
                break
            drafts.append(truth[j])
        dspark = drafts + [None] * (BLOCK - len(drafts))
        run, source = history.match()
        if run >= MIN_MATCH:
            cursor = (source, len(s))
            cap = min(INITIAL << doublings, LOOKAHEAD)
            distance = len(s) - source
            offered = min(cap, distance, max(alloc, BLOCK))
            proposal = s[source : source + offered]
            next_alloc = max(BLOCK, min(2 * cap, LOOKAHEAD, distance))
        else:
            next_alloc, proposal = BLOCK, dspark
            if run < GRAM and use_resume:
                found = resume(s, cursor, dspark)
                if found:
                    source, tail, agree = found
                    resumed += 1
                    right = 0
                    while (
                        right < BLOCK
                        and right < len(truth)
                        and source + right < len(s)
                        and s[source + right] == truth[right]
                    ):
                        right += 1
                    key = f"run {tail}, agree {min(agree, 2)}{'+' if agree > 1 else ''}"
                    entry = stats.setdefault(key, [0, 0, 0])
                    entry[0] += 1
                    entry[1] += right
                    entry[2] += len(drafts)
            if source >= 0:
                n = min(BLOCK, len(s) - source)
                agree = 0
                while agree < n and dspark[agree] == s[source + agree]:
                    agree += 1
                if agree < n and accept[agree] < SPLICE_CONF:
                    proposal = dspark[:agree] + s[source + agree : source + n] + dspark[n:]
        accepted = 0
        while accepted < min(len(proposal), len(truth)) and proposal[accepted] == truth[accepted]:
            accepted += 1
        if run >= MIN_MATCH:
            if accepted == len(proposal):
                doublings = min(doublings + 1, 16)
            else:
                doublings = max(doublings - 1, 0) if accepted >= INITIAL else 0
        else:
            doublings = 0
        take = min(accepted + 1, len(new) - done)
        for token in new[done : done + take]:
            history.append(token)
        done += take
        steps += 1
        alloc = next_alloc
    return steps, resumed


def cases(repo, count, pattern):
    git = ["git", "-C", repo]
    log = subprocess.run(
        [*git, "log", "--no-merges", "--diff-filter=M", "--format=@%H", "--name-only", "--", pattern],
        capture_output=True, text=True, check=True,
    ).stdout
    seen, commit = 0, None
    for line in log.splitlines():
        if line.startswith("@"):
            commit = line[1:]
        elif line and seen < count:
            pair = [
                subprocess.run([*git, "show", f"{rev}:{line}"], capture_output=True)
                for rev in (f"{commit}^", commit)
            ]
            if any(r.returncode for r in pair):
                continue
            old, new = (TOKEN.findall(r.stdout.decode("utf-8", "replace")) for r in pair)
            if 300 <= len(new) <= 20_000 and 300 <= len(old) <= 20_000 and old != new:
                seen += 1
                yield f"{commit[:9]}:{line}", old, new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("--files", type=int, default=100)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--pattern", default="*.py")
    parser.add_argument("--accept", type=float, nargs=BLOCK, default=[0.70, 0.54, 0.50, 0.53, 0.50],
                        help="chance each draft is right given the ones before it")
    parser.add_argument("--out")
    args = parser.parse_args()
    totals = {"files": 0, "tokens": 0, "steps": 0, "steps_with_resume": 0, "resumed_steps": 0}
    stats, changes = {}, []
    for index, (name, old, new) in enumerate(islice(cases(args.repo, args.skip + args.files, args.pattern), args.skip, None)):
        before, _ = walk(old, new, args.accept, random.Random(index), False, stats)
        after, resumed = walk(old, new, args.accept, random.Random(index), True, stats)
        totals["files"] += 1
        totals["tokens"] += len(new)
        totals["steps"] += before
        totals["steps_with_resume"] += after
        totals["resumed_steps"] += resumed
        changes.append(after / before - 1)
    changes.sort()
    n = len(changes)
    result = {
        "accept": args.accept, "pattern": args.pattern, "skip": args.skip, **totals,
        "steps_change_pct": round(100 * (totals["steps_with_resume"] / totals["steps"] - 1), 2),
        "file_change_pct": {q: round(100 * changes[min(n - 1, int(n * f))], 2)
                            for q, f in (("best", 0), ("median", 0.5), ("p90", 0.9), ("worst", 1))},
        "resume_by_evidence": {
            k: {"steps": v[0], "source_tokens_right_of_5": round(v[1] / v[0], 2),
                "dspark_tokens_right_of_5": round(v[2] / v[0], 2)}
            for k, v in sorted(stats.items())
        },
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        with open(args.out, "x") as out:
            out.write(text + "\n")


if __name__ == "__main__":
    main()
