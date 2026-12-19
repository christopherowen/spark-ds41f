# Decision

**Conclusion:** keep the revised release-test runner behavior. On the same four-file
fixture under pytest 8.4.2, the original runner exited 0 with `2 passed, 2 skipped`
while leaving the empty file, the all-skipped file and the collection-skipped file
unflagged. The revised runner exited 1 and named all three files without passes
(`test_empty.py - no tests`, `test_importorskip.py - all skipped`,
`test_skip.py - all skipped`). The revised `results.jsonl` collection-skip reason is
clean: `Skipped: could not import 'nonexistent_module_xyz': No module named
'nonexistent_module_xyz'`, containing the dependency name and no absolute path.

Evidence:
- [runs/original-runner.txt](runs/original-runner.txt)
- [runs/revised-runner.txt](runs/revised-runner.txt)
- [results.json](results.json)

The revised runner extracts the dependency reason from the real pytest 8.4.2
collection-skip tuple (file-level JUnit testcase with message `collection skipped`);
the targeted host suite passed (21 tests run, 1 POSIX-only `lab.suite_verdict` test
skipped on Windows, all 21 passing in Linux;
[runs/host-release-tests.txt](runs/host-release-tests.txt)) and the full host suite
passed (1,037 tests, OK; [runs/host-full-suite.txt](runs/host-full-suite.txt)).

**Remaining check:** the GPU release image was not run. This fixture establishes the
host-side verdict on these four files only; it does not establish which files would
skip in a particular release image.
