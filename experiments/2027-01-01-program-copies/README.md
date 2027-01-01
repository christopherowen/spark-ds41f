# The swap of GPU programs could damage the engine's memory

Since 2026-12-28 an engine that reads experts into slots gives the host's copies of loaded GPU
programs a file (`worker/program_copies.py`), which saves 0.8 to 1.07 GiB. On 2027-01-01 a start on
one Spark ended in an `AssertionError` of Python's `annotationlib`:
`isinstance(node, (ast.AST, str))` was false for the name `bool`, which is a built-in and never gets
there. Nothing in our code or vLLM's can cause that. Memory of the process had changed.

Base: `9ae8b7aaf56`, image `exp-candidate-92-r11d`. Variable: which programs are swapped.

## Cause

The swap copies a program's pages to a file, compares both, and puts the file's pages in their place.
What is written between the comparison and the swap is lost. The code relied on nobody writing to a
loaded program.

That holds for a program that has an allocation of its own. But the search took everything that looked
like a program, also the remains of freed ones in malloc's shared heap. malloc gives such memory to
somebody else, and the pages between the remains hold other data, Python's objects among them.

- On one Spark 1,234 programs were found. 156 of them have pages of their own: 0.98 of the 1.07 GiB. The
  other 1,078 share 61 MiB.
- A second swap, after the graph captures, found 809 programs and moved 0.0 GiB. All were such remains.
  It did nothing but carry the danger.
- The failed start made this second swap at 21:05:11.784. Python failed at 21:05:11.889, 0.1 s later
  ([log](receipts/failed-start.txt)).

## What the diagnosis showed

`overlay/program_copies.py` does the same swap and writes down the kind of each page, which pages differ
from their copy after 0, 0.3 and 3 s, and whether a write was lost. 18 starts
([each start](receipts/starts.txt), [what it wrote down](receipts/diagnosis.txt)):

| | Pages with an allocation of their own | Shared pages |
|---|---|---|
| Pages per start | 16,571 of 64 KiB | about 1,000, in the second swap 60 |
| Starts in which somebody wrote to one around its swap | 0 of 18 | **9 of 18** |
| Writes seen to be lost | 0 | 0 |

So the danger is shown, and what it hits. The loss itself was not seen: between the comparison and the
swap are a few microseconds, and a wait of 5 ms (11 starts) or 200 ms (6 starts) there did not catch one
either. The pieces that somebody wrote to were all smaller than 1 MiB, so none had pages of its own
(7 starts by the comparison, 2 more by a later look). That the failed start was such a loss is the likely reading of its timing and of the error, not
a proof.

`own_references.py` rules out another suspicion, that the swap itself takes references from Python's
objects in the page: 200 swaps of the pages that hold the types of `ctypes` lost none.

## Fix

- Only a program in an allocation with pages of its own is swapped, and only the program's pages.
  malloc unmaps such an allocation when it is freed, so what is there is in use.
- The second swap is gone.
- The other Python threads stay out between comparison and swap (`ctypes.PyDLL`).

The engine still moves 156 programs, 0.98 GiB. The 0.09 GiB that stay are the price. Four starts with the
fix (`tp1-fix`) ended well and gave the same answers.

`MALLOC_MMAP_THRESHOLD_=1048576` in the cluster profile makes this reliable: from 1 MiB on, an
allocation always has pages of its own. Without it malloc raises that size by itself. In a small test
program without the setting, most of the large programs were in the shared heap.

## Tests

`tests/v1/worker/test_program_copies.py`, in the image on `dgx1`: 8 passed with the fix. With the old
code `test_only_programs_with_pages_of_their_own_are_moved` fails and the 7 others pass.
`test_kernels_start_from_programs_moved_to_a_file` now runs with the profile's malloc setting: without
it the stricter search finds too few programs there.

## Commands

On a node whose `~/spark-hold.json` names `$HOLDER`, in a checkout of this branch:

```bash
experiments/2027-01-01-program-copies/starts.sh tp1-wait 5 ~/runs/prog
```

`tp1-look` and `tp1-wait` ran from `f5c406a8192`, `tp1-wait-long` from `980310bfa29`, `tp1-fix` from
`c50b3ce7450`.
