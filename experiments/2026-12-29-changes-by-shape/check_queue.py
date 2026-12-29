#!/usr/bin/env python3
"""Check that no own change is missing from queue.md. Prints one line for each fault and exits with 1; silent when all is well.

    check_queue.py            fetch, then check
    check_queue.py --write    also write the four counts at the top of queue.md
    check_queue.py --no-fetch take the branches as they are in this clone

Faults it names:
- a commit under packages/ or patches/ since 27 December, on any branch origin/exp/* or origin/fix/*, that is not in the candidate (neither by hash nor
  by patch) and belongs to no row. queue-commits.tsv says which commit belongs to which row; the same patch or the same title elsewhere
  belongs to that row too;
- a row "in the candidate" whose commit is not in it;
- a row "next" whose branch does not merge with the candidate's tip, has unsafe memory code, a commit of FAULTS without its cure, or the idle reads and the return of the cache without their joint form, or
  that lacks a step, a person or a time, or whose time has passed. A row `handed over` more than 12 hours
  ago gets a warning. A branch for one Spark without 16c1ccecd16 gets a warning, and one that conflicts in code with PLANNED or has 5,927 slots without
  the repair of their start. A row whose
  time begins with `reading only until` needs no time and no branch yet, but gets a warning each time;
- a row "parked" without what it lacks, or "dropped" without a reason;
- a row "parked" whose code is in one of BUILDS, our best builds of one Spark, but not in the candidate, unless it says "Stays parked:" and why;
- a commit of a "next" row that is not on the row's branch, unless queue-commits.tsv calls it `older`: its newer form is there.
Merge commits count when they add at least 5 lines that no parent has. It reads Git and changes no branch.
"""

import concurrent.futures
import datetime
import re
import subprocess
import sys
from pathlib import Path

CANDIDATE = "origin/exp/2026-12-27-candidate-91"
BRANCHES = ("--remotes=origin/exp", "--remotes=origin/fix")
SINCE = ["--no-merges", "--since-as-filter=2026-12-27T00:00:00Z"]
CODE = ["--", "packages", "patches"]
IDLE = "Read the idle time's experts also after an answer that read ahead"
FAULTS = [  # commits with a known fault, by the start of their titles; what cures a branch that has one, also by title
    # 5aff3c52cf7, bc9c20312fd: the thread that reads in idle times ends with "io_uring_submit failed: File exists". Cure: 338894b2e36
    ("5aff3c52cf7, the idle thread ends", IDLE, ("Take back the landing of reads by the idle thread", f'Revert "{IDLE}')),
    # 078a99576d2, fb42429453e: in steps of more than 32 rows the pair weights of copied text's experts grow without end, and those experts
    # cannot leave their slots until the next ordinary step. Speed only. Cure: 917f98738c9
    ("078a99576d2, weights of copied text grow without end", "Name the experts of copied text from where it was first", ("Copied text: leave the pair weights alone in steps that run as prompts",)),
    # fe0b7f3c7d3: wrong sums on one and two Sparks when an expert has no slot. Cure: e27e5c17e78
    ("fe0b7f3c7d3, expert kernels leave out tiles", "Expert kernels of a decode step: blocks take the used tiles in turn",
     ("Dead expert rows: with a slot map every slab keeps a block of its own",)),
]
# 569d197ceb2, 493b8aaeda6, ca44cd5547e: kernels read host memory that is a file's or not locked. The cure is the form of
# 2026-12-29-freed-memory-for-candidate-91, so this is judged by content: no MappedTable, the others only with lock_for_kernels.
UNSAFE_CLASS, LOCKED_CLASS, LOCK = "class MappedTable", "class (HostRows|PositionTable)", "lock_for_kernels"
# 1cbaaf21188 looks at the available memory while no step runs, from the thread for the idle times. 2026-12-29-idle-reads-for-short-questions
# removes that thread. A branch with both changes needs the joint form, where the look has a place of its own, or an engine that serves
# nothing keeps PyTorch's cache until the memory guard stops it. So a tip with both is refused until JOINT names the commit that joins them,
# by the start of its title; and a tip with the look has to have the call and its test.
WATCH = "Cache back when low: also look while the engine is idle"
NO_THREAD = "Reads in idle times: start when the last request has gone"  # 37c778fd186
JOINT = ("Reads in a pause together with the return of PyTorch's cache",)  # b38ffc5f96a
WATCH_CALL, WATCH_TEST = r"self\._watch_(cache|memory)\(\)", "def test_the_available_memory_is_watched_while_idle"
# 5,927 slots without 3e539f9470c: beside a connected screen the memory guard stops the start (dgx1, 29 December, 07:47:52 UTC). Refused on the
# candidate and on the planned branches; a next row gets a warning, because it may be measured on a node without a screen.
MORE_SLOTS = "One Spark with 64 KiB pages: 5,927 expert slots instead of 5,869"  # ee1b3ea98e3
START_ROOM = "Slots leave room: the pool itself knows when the start is over"  # 6eddce88119 before it changed nothing
# Late moves overwrite experts just read (one Spark). r15 and r16 have the fault, 16c1ccecd16 cures it.
MOVES = "Read new experts into a slot only after a move has filled it"
BUILDS = ("bc9c20312fd", "f9426257f90")  # the recorded stack and the test build of one Spark, 29 December
STAYS = "Stays parked:"
PLANNED = (  # the next rounds for the candidate, in order; a row that conflicts with one gets one warning
    "origin/exp/2026-12-29-rounds-four-to-six",
    "origin/exp/2026-12-29-read-ahead-in-attention-for-candidate-91",
    "origin/exp/2026-12-29-one-spark-memory",
    "origin/exp/2026-12-29-pair-counts-on-round-six",
    "origin/exp/2026-12-29-kernels-for-the-ring",
)
HANDED_OVER = datetime.timedelta(hours=12)  # a row handed over longer ago and not in the candidate gets a warning
HERE = Path(__file__).resolve().parent
STATES = ("next", "parked", "dropped", "in the candidate")
COLUMNS = ("order", "name", "state", "branch", "gives", "shapes", "lacks", "who", "when")


def run(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], input=stdin, capture_output=True, text=True, errors="replace")


def git(*args: str, stdin: str | None = None) -> str:
    done = run(*args, stdin=stdin)
    if done.returncode:
        sys.exit(f"git {' '.join(args[:3])}: {done.stderr.strip()}")
    return done.stdout


def ref(branch: str) -> str:
    """A branch as the rows name it: under exp/ unless it says fix/."""
    return f"origin/{branch}" if branch.startswith("fix/") else f"origin/exp/{branch}"


def patches(*revisions: str) -> dict[str, str]:
    """Commit -> id of its patch."""
    log = git("log", "-p", *SINCE, "--format=commit %H", *revisions, *CODE)
    return {commit: patch for patch, commit in (line.split() for line in git("patch-id", "--stable", stdin=log).splitlines())}


def own_merges() -> dict[str, str]:
    """Merge commit outside the candidate -> title, for those that add lines which none of their parents has."""
    log = git("log", "--merges", "--since-as-filter=2026-12-27T00:00:00Z", "--remerge-diff", "--format=commit %H%x09%s", *BRANCHES, "--not", CANDIDATE, *CODE)
    added, titles, commit, file = {}, {}, "", ""
    for line in log.splitlines():
        if match := re.match(r"commit ([0-9a-f]{40})\t(.*)", line):
            commit, titles[match[1]] = match[1], match[2]
        elif line.startswith("+++ "):
            file = line[6:]
        elif line.startswith("+") and len(line.strip("+ ")) > 8:
            added.setdefault(commit, []).append((file, line[1:].strip()))

    def own(commit: str) -> int:
        lines = {}
        for parent in git("rev-list", "--parents", "-1", commit).split()[1:]:
            for file in {file for file, _ in added[commit]}:
                lines.setdefault(file, set()).update(line.strip() for line in run("show", f"{parent}:{file}").stdout.splitlines())
        return sum(line not in lines[file] for file, line in added[commit])

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return {commit: titles[commit] for commit, count in zip(added, pool.map(own, added)) if count >= 5}


def read_rows(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split(" | ")]
        if line.startswith("| ") and cells[0].isdigit():
            if len(cells) != len(COLUMNS):
                sys.exit(f"row {cells[0]} has {len(cells)} columns instead of {len(COLUMNS)}")
            row: dict = dict(zip(COLUMNS, cells))
            row["key"] = re.match(r"`([a-z0-9-]+)`", row["name"])[1]
            row["branches"] = re.findall(r"`((?:fix/)?20\d\d-\d\d-\d\d-[^`]+)`", row["branch"])
            row["commits"] = re.findall(r"`([0-9a-f]{7,40})`", row["branch"])
            rows.append(row)
    return rows


def due(when: str) -> tuple[datetime.datetime, bool] | None:
    """The time in a cell, such as `29 Dec 06:15` (UTC), and whether it says when the row was handed over for the candidate."""
    if not (found := re.search(r"(\d+) Dec (\d\d):(\d\d)", when)):
        return None
    return datetime.datetime(2026, 12, *map(int, found.groups()), tzinfo=datetime.timezone.utc), when.startswith("handed over")


def unsafe_memory(tip: str) -> str | None:
    if run("grep", "-q", UNSAFE_CLASS, tip, "--", "packages").returncode == 0:
        return UNSAFE_CLASS
    for file in run("grep", "-lE", LOCKED_CLASS, tip, "--", "packages/*/spark_ds41/*.py").stdout.splitlines():
        if "/tests/" not in file and LOCK not in git("show", file):
            return f"{Path(file).name} without {LOCK}"
    return None


def lost_watch(tip: str) -> str | None:
    held = git("log", "--since-as-filter=2026-12-27T00:00:00Z", "--format=%s", tip).splitlines()
    if not any(title.startswith(WATCH) for title in held):
        return None
    if any(title.startswith(NO_THREAD) for title in held) and not any(title.startswith(JOINT) for title in held):
        return "it has the idle reads (37c778fd186) and the return of the cache (1cbaaf21188) without their joint form"
    call = run("grep", "-qE", WATCH_CALL, tip, "--", "packages/spark_ds41/spark_ds41").returncode == 0
    if call and run("grep", "-q", WATCH_TEST, tip, "--", "packages/spark_ds41/tests").returncode == 0:
        return None
    return "nothing looks at the available memory while the engine is idle, or its test is gone (1cbaaf21188)"


def no_start(tip: str) -> str | None:
    held = git("log", "--since-as-filter=2026-12-27T00:00:00Z", "--format=%s", tip).splitlines()
    if any(title.startswith(MORE_SLOTS) for title in held) and START_ROOM not in held:
        return "5,927 slots without 3e539f9470c, which does not start on a Spark with a screen"
    return None


def check_next(row: dict, warnings: list[str], unmoved: list[str]) -> list[str]:
    faults = [f"no {what}" for column, what in (("lacks", "missing step"), ("who", "person")) if row[column] in ("", "-")]
    now = datetime.datetime.now(datetime.timezone.utc)
    if reading := row["when"].startswith("reading only until "):
        warnings.append(f"warning, {row['key']}: no time yet, {row['when']}")
    elif re.match(r"step [a-f], ", row["when"]):
        pass  # a step of the plan at the top of queue.md, which has no times
    elif not (time := due(row["when"])):
        faults.append(f"no time: {row['when']}")
    elif time[1] and now - time[0] > HANDED_OVER:
        warnings.append(f"warning, {row['key']}: {row['when']}, still not in the candidate")
    elif not time[1] and now > time[0]:
        faults.append(f"its time has passed: {row['when']}")
    if not row["branches"] and not reading:
        faults.append("no clean branch")
    for branch in row["branches"][:1]:
        tip = ref(branch)
        if run("rev-parse", "-q", "--verify", tip).returncode:
            faults.append(f"{branch} is not on origin")
            continue
        merged = run("merge-tree", "--write-tree", "--name-only", "--no-messages", CANDIDATE, tip)
        if merged.returncode:
            files = [file for file in merged.stdout.splitlines()[1:] if file]
            faults.append(f"{branch} does not merge: {', '.join(files[:4])}{' ...' if len(files) > 4 else ''}")
        if fault := unsafe_memory(tip):
            faults.append(f"{branch} has unsafe memory code: {fault}")
        if fault := lost_watch(tip):
            faults.append(f"{branch}: {fault}")
        if fault := no_start(tip):
            warnings.append(f"warning, {row['key']}: {fault}; join it before the hand-over")
        held = git("log", *SINCE, "--format=%s", tip).splitlines()
        for name, bad, cures in FAULTS:
            if any(title.startswith(bad) for title in held) and not any(title.startswith(cures) for title in held):
                faults.append(f"{branch} has a known fault without its cure: {name}")
        if MOVES not in held and re.search(r"\b(one|all)\b", row["shapes"]) and row["key"] != "reads-after-moves":
            unmoved.append(row["key"])
        faults += [f"{commit} is not on {branch}" for commit in row["commits"] if run("merge-base", "--is-ancestor", commit, tip).returncode]
    return [f"next, {row['key']}: {fault}" for fault in faults]


def main() -> int:
    if "--no-fetch" not in sys.argv:
        git("fetch", "-q", "--no-tags", "origin", "+refs/heads/exp/*:refs/remotes/origin/exp/*", "+refs/heads/fix/*:refs/remotes/origin/fix/*")
    page = HERE / "queue.md"
    text = page.read_text()
    rows = read_rows(text)
    keys = [row["key"] for row in rows]
    faults = [f"two rows: {key}" for key in sorted({key for key in keys if keys.count(key) > 1})]
    faults += [f"unknown state: {row['key']}: {row['state']}" for row in rows if row["state"] not in STATES]

    inside, outside = patches(CANDIDATE), patches(*BRANCHES, "--not", CANDIDATE)
    titles = dict(line.split("\t", 1) for line in git("log", *SINCE, "--format=%H%x09%s", *BRANCHES, *CODE).splitlines())
    known, known_titles, current = {}, {}, {}
    for line in (HERE / "queue-commits.tsv").read_text().splitlines():
        key, commit, form, title = line.split("\t")
        if key not in keys:
            faults.append(f"queue-commits.tsv names a row that is not there: {key}")
        known[commit], known_titles[title] = key, key
        if form != "older":
            current.setdefault(key, []).append((commit, title))
    known_patches = {patch for commit, patch in outside.items() if commit[:11] in known}
    in_candidate = set(inside.values())
    for commit, patch in outside.items():
        if patch not in in_candidate and patch not in known_patches and titles[commit] not in known_titles:
            faults.append(f"no row: {commit[:11]} {titles[commit]}")

    for branch in git("branch", "-r", "--list", "origin/fix/20*", "--no-merged", CANDIDATE, "--format=%(refname:lstrip=3)").split():
        if branch >= "fix/2026-12-26" and f"`{branch}`" not in text:
            faults.append(f"no row: the branch {branch}")

    for commit, title in own_merges().items():
        if commit[:11] not in known and title not in known_titles:
            faults.append(f"no row: {commit[:11]} {title} (a merge with code of its own)")
    for row in rows:
        if row["state"] == "next" and row["branches"]:
            tip = ref(row["branches"][0])
            if run("rev-parse", "-q", "--verify", tip).returncode:
                continue  # check_next says that it is not on origin
            held = set(run("log", *SINCE, "--format=%s", tip).stdout.splitlines())
            for commit, title in current.get(row["key"], []):
                if title not in held and run("merge-base", "--is-ancestor", commit, tip).returncode:
                    faults.append(f"next, {row['key']}: {commit} is not on {row['branches'][0]}: {title}")

    for tip in (CANDIDATE, *PLANNED):
        if run("rev-parse", "-q", "--verify", tip).returncode == 0:
            faults += [f"{tip[11:]}: {fault}" for fault in (lost_watch(tip), no_start(tip)) if fault]

    warnings: list[str] = []
    unmoved: list[str] = []
    build = max(int(number) for number in re.findall(r"candidate-91 r(\d+)", git("log", "-30", "--format=%s", CANDIDATE)))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for found in pool.map(lambda row: check_next(row, warnings, unmoved), [row for row in rows if row["state"] == "next"]):
            faults += found
    for row in rows:
        if row["state"] == "next" and row["commits"] and all(run("merge-base", "--is-ancestor", commit, CANDIDATE).returncode == 0 for commit in row["commits"]):
            faults.append(f"next, {row['key']}: it is in the candidate now, change its state")
        if row["state"] == "in the candidate":
            for commit in row["commits"]:
                if run("merge-base", "--is-ancestor", commit, CANDIDATE).returncode and outside.get(git("rev-parse", commit).strip()) not in in_candidate:
                    faults.append(f"not in the candidate: {row['key']} {commit}")
            if not row["commits"]:
                faults.append(f"in the candidate without a commit: {row['key']}")
        if row["state"] in ("parked", "dropped") and row["lacks"] in ("", "-"):
            faults.append(f"{row['state']} without {'what it lacks' if row['state'] == 'parked' else 'a reason'}: {row['key']}")

    for build_tip in BUILDS:
        held_patches = set(patches(build_tip).values())
        held = set(git("log", *SINCE, "--format=%H%n%s", build_tip, *CODE).splitlines())
        for row in rows:
            if row["state"] == "parked" and STAYS not in row["lacks"]:
                own = [commit for commit in outside if known.get(commit[:11]) == row["key"]]
                own = [commit for commit in own if commit in held or titles[commit] in held or outside[commit] in held_patches]
                if own:
                    faults.append(f"parked, {row['key']}: its code is in our build {build_tip}, not in the candidate, and it does not say why: {', '.join(commit[:11] for commit in own[:3])}")

    if "--write" in sys.argv:
        tip = git("rev-parse", "--short=11", CANDIDATE).strip()
        count = {state: sum(row["state"] == state for row in rows) for state in STATES}
        head = (
            f"<!-- counts -->\n**In the candidate {count['in the candidate']}, next {count['next']}, parked {count['parked']}, "
            f"dropped {count['dropped']}.** Counted against candidate-91 r{build} (`{tip}`).\n<!-- /counts -->"
        )
        page.write_text(re.sub(r"<!-- counts -->.*?<!-- /counts -->", head, text, count=1, flags=re.S))
    warned: set[str] = set()
    for planned in PLANNED:
        if run("rev-parse", "-q", "--verify", planned).returncode or run("merge-base", "--is-ancestor", planned, CANDIDATE).returncode == 0:
            continue
        for row in rows:
            tip = ref(row["branches"][0]) if row["state"] == "next" and row["branches"] and row["key"] not in warned else ""
            if not tip or run("rev-parse", "-q", "--verify", tip).returncode or run("merge-base", "--is-ancestor", tip, planned).returncode == 0:
                continue
            merged = run("merge-tree", "--write-tree", "--name-only", "--no-messages", planned, tip)
            files = [Path(file).name for file in merged.stdout.splitlines()[1:] if file and file.startswith(("packages/", "patches/"))]
            if merged.returncode and files:
                warned.add(row["key"])
                warnings.append(f"warning, {row['key']}: conflicts with the next round {planned[11:]}: {', '.join(files)}")
    if unmoved and MOVES not in git("log", *SINCE, "--format=%s", CANDIDATE).splitlines():
        warnings.append(f"warning, without 16c1ccecd16, do not time or serve one Spark from these branches alone: {', '.join(sorted(unmoved))}")
    for line in [*faults, *sorted(warnings)]:
        print(line)
    return bool(faults)


if __name__ == "__main__":
    sys.exit(main())
