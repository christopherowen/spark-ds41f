# Name the changed tokenizer test in the release's list

**Status:** done. The test passed in the image of r12 with patch 0061 on dgx2, 29 December, 06:56 UTC: 11 passed, 1 skipped (`results/dgx2.txt`).

- **Base:** candidate-91 r18, `274d3c7a116`.
- **What:** one line in `config/release-tests.json`: `tests/tokenizers_/test_hf.py` belongs to the tests a release runs.
- **Why:** vLLM patch 0061 of r18 changes the file and adds two tests. `scripts/release_tests.py check` refuses a changed test file that the list does not name.
- **Found:** `check` on a tree with all 61 patches (`367cb56e4213`, the tree of the lock), 29 December: one problem, this file. A first run on the tree as `upstream prepare` leaves it said something else and does not count: the patches
  are there as changes without a commit, and `check` compares commits.
- **What the tests load:** nothing from the network. The release's plugin gives `gpt2` DeepSeek's own tokenizer; the case with `zai-org/chatglm3-6b` is skipped offline.
- **To run:** `test.sh OUT.txt` on a node with the image of r12.

## Cluster shapes

Acts on no shape: a list of tests.
