# Release gate when selected files run no tests

Base `cba3ceef871fff45c754eecf157fbbf11ce24943`. The variable is how the release
runner interprets the same pytest reports. This is a host-side correctness check;
it uses no model, GPU, or serving configuration.

## Problem and change

The original runner returned success for an empty manifest and for a passing file
beside a file with no collected tests, only skips, or a collection skip. The revised
runner requires at least one pass per selected file and no failures or errors; a file
with no pass makes the runner exit 1 and, when it has no per-test failures, is reported
as `ERROR <file> - <status>`.
It also records `passed_ids` and skip reasons, and emits `RELEASE_TEST_NEW_SKIPS` for
previously passing IDs that now skip when the manifest supplies `reference_passed`.

Pytest 8.4.2 reports a module-level `pytest.importorskip` as a file-level JUnit
testcase with `classname=""` and `message="collection skipped"`. Its element text is a
Python tuple `(path, line, "Skipped: could not import ...")`, and report paths are
normalized to `/` on Windows. The revised runner parses that tuple and uses its last
item as the reason, falling back to plain element text or `message`. The earlier
implementation lost the dependency name because it only read the generic `message`.

## Evidence

Raw receipts: [runs/original-runner.txt](runs/original-runner.txt) and
[runs/revised-runner.txt](runs/revised-runner.txt). Structured summary:
[results.json](results.json). Conclusion and remaining check:
[decision.md](decision.md).

| Selected files | Expected exit | Original | Revised |
| --- | ---: | ---: | ---: |
| Empty manifest or no tests collected | 1 | 0 | 1 |
| Passing file plus empty file | 1 | 0 | 1 |
| Passing file plus all-skipped file | 1 | 0 | 1 |
| All skipped after a chunk timeout and retry | 1 | 0 | 1 |
| One file with both a pass and a skip | 0 | 0 | 0 |
| Four-file fixture: pass, skip, collection skip, empty | 1 | 0 | 1 |

The first five rows summarize the host unit tests (which exercise the revised runner
with mocked reports) and the original runner's pre-change behavior. The last row is the
recorded four-file fixture in `runs/original-runner.txt` and
`runs/revised-runner.txt`.

The four-file fixture had `test_pass.py` (two passes), `test_skip.py` (one skip),
`test_importorskip.py` (module-level `pytest.importorskip('nonexistent_module_xyz')`),
and `test_empty.py` (empty), under pytest 8.4.2. Both runners reported
`2 passed, 2 skipped`. The original exited 0 and left the three files without passes
unflagged; the revised exited 1 and named `test_empty.py` (`no tests`),
`test_importorskip.py` (`all skipped`), and `test_skip.py` (`all skipped`). The revised
collection-skip reason is
`Skipped: could not import 'nonexistent_module_xyz': No module named 'nonexistent_module_xyz'`
(contains the dependency name, no absolute path).

## Tests

The targeted host suite passed:
`python -B -m unittest discover -s tests -p test_release_tests.py -v` ran 21 tests,
OK with 1 skipped (the POSIX-only `lab.suite_verdict` test is skipped on Windows; all
21 pass in a Linux checkout); see
[runs/host-release-tests.txt](runs/host-release-tests.txt). The full host suite also
passed in a Linux checkout: `python3 -B -m unittest discover -s tests` ran 1,037
tests, OK; see [runs/host-full-suite.txt](runs/host-full-suite.txt). The real-format
collection-skip test checks that the runner keeps the dependency reason and that
`newly_skipped` attributes the skip to the affected reference test IDs
(`collection: true`). A separate POSIX-only test checks that `lab.suite_verdict` reads
the `RELEASE_TEST_NEW_SKIPS` marker and ignores malformed markers. The GPU release
image was not run.

## Reproduce

From the repository root, with `<TEMP>` standing for a temp directory:

```sh
# pytest 8.4.2 in a temp target (skip if already installed there)
python -m pip install --target <TEMP>/pytest842 pytest==8.4.2
# builds the temp fixture, runs original and revised via main(), prints both
python -B experiments/2026-12-18-release-test-skips/reproduce.py \
  <TEMP>/pytest842 <TEMP>/ds41f-release-fixture
# targeted host suite
python -B -m unittest discover -s tests -p test_release_tests.py -v
```

[reproduce.py](reproduce.py) materializes the base runner with `git show` and sets
`runner.BASETEMP` under the work directory, so it writes nothing in the repository.

## Limits

Keep partial skips visible: a previous pass that now skips is reported when a
reference with passing IDs is supplied; counts alone cannot recover prior test
identities. The GPU release image was not run, so this fixture does not establish
which files would skip in a particular release image.
