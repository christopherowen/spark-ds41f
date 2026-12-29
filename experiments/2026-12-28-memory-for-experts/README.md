# Memory of one Spark for expert slots

Status: open, nothing promoted.

- Base commit: `3110838d417` (candidate-91, build r10), shape tp1 on a 4 KiB kernel,
  profile `experiments/2026-12-27-candidate-91/tp1-4k.json` with 5,472 expert slots.
- Question: which of the memory that one Spark holds beside the experts can be freed
  without changing any output, and how much faster is the engine with that memory as
  expert slots?
- The one intended variable: the number of expert slots, at the same MemAvailable while
  serving. Every part that frees memory is a commit of its own and is measured in GiB for
  itself before the slots are raised.

An expert slot takes 17 MiB, so 1 GiB is 60 slots. Out of scope: the KV memory
(worked on in `exp/2026-12-28-kv-memory-for-experts`).

## Rule, written before the runs

Keep it if both boots with it beat both without it in one-request decode, nothing else is
slower beyond the spread, and all answers at temperature 0 are identical.

Changed on 2026-12-28, after the first memory measurements and before any timed run: there
is no minimum gain. Every part that frees memory for good counts, however few slots it
gives, as long as nothing else gets slower. Each part is a commit that merges alone. A part
that costs something is not dropped before a variant without the cost has been looked for.

Final runs: two boots with and two without, alternating, on one node: 5,472 slots against
the raised number, with MemAvailable while serving never below the base's lowest. One
request (prose and code), four requests, and prompts of about 30K and 120K tokens. Decode
speed counts from the first token; time to first token is separate. At most 30 minutes a
boot.

## Where the memory is before any change

From the recorded r10 boots on one node (MemTotal 123.2 GiB, 118.4 available with the
engine stopped, 4.5 while serving):

| what | GiB |
|---|---:|
| expert slots (5,472) | 91 |
| other weights | 11.4 |
| KV cache | 2.56 |
| CUDA graphs, 52 captures | 1.5 |
| engine workspace | 0.7 |
| engine process, host memory | 3.4 |
| API server process, host memory | 1.0 |

Parts looked at, in the order they are tried:

1. The unused quarter of the two packed vocabulary tables (630 MiB by arithmetic). Both
   tables are packed from 16 to 12 bits in place after loading, and the freed end stays
   inside the weight arena.
2. Host memory of the engine: a 646 MiB anonymous area that is mostly zero pages and a
   1,155 MiB heap.
3. CUDA graphs: 36 of the 52 captures are for the secondary selectors.
4. Token embedding rows read from the drive (947 MiB after part 1, less a row cache).
5. The exact output head beside its 8-bit screening copy.

## Tools

- `breakdown.py`: memory of a serving node by owner (root, on the node).
- `heap.py PID [MIN_MIB]`: what the heap and the large anonymous areas of a live process
  hold (root, on the node).

- `tensor_list.py` (with `tensor_list.pth`): the engine's GPU tensors by what holds them.
- `unit.sh`: unit tests or a script in the image with the checked-out package.
- `gpu_programs.py`, `head_planes.py`, `mapped_table.py`, `position_rows.py`, `gather_rows.py`:
  measurements for single parts, see below.

## The parts

Each is a commit, or a few, that merges alone. "For good" is memory that is free at all times;
"between long prompts" is memory that a prompt chunk of 4,096 tokens or more still needs.

| part | shapes | freed | how measured |
|---|---|---:|---|
| ends of the packed vocabulary tables | tables in ordinary memory | 0.62 GiB | arithmetic (2 x 316 MiB), in the weights' sum |
| one set of secondary graphs, 28 captures for 52 | one Spark | 0.21 GiB | capture memory 1.80 to 1.59 GiB |
| token rows from the checkpoint file (taken out again, see below) | one Spark | 0.92 GiB | the packed table's size (947 MiB) |
| the row reader's large cache rows wait in its early buffers | all | 0.37 GiB, before the first long prompt | two 192 MiB buffers gone from the lists |
| host copies of GPU programs in a file | one Spark | 0.83 GiB | the engine's own count, 1,186 programs |
| the row reader's rings share their buffers | all | 0.07 GiB | the engine's ordinary memory |
| the readers share the early buffers for large steps | all | 0.19 GiB, after the first long prompt | size of the second buffer |
| 16 KiB a read, not 64 | all | 0.05 GiB | the engine's ordinary memory, 1.85 to 1.80 GiB |
| the drafter's token table in the display memory | profiles with `display_carveout_weights` off | 0.03 GiB | net of the table it displaces |
| one vocabulary for the API server's tokenizers | all (a vLLM patch) | 0.16 GiB in a process of its own, 0.04 in the server | see below |
| rotary position tables: memory only for the rows in use | one Spark | 0.44 GiB | 512 MiB less the 64 locked |
| the row readers' host memory lent | one Spark | 0.62 GiB between long prompts | sizes; in a boot only together with the rest |

**Corrected on 2026-12-29:** with 64 KiB pages a kernel that reads a mapped file can hang, and one that reads ordinary private memory can get wrong words
(`2026-12-28-one-spark-gains`, "Host memory that kernels read"). The token rows are therefore back in memory. The position tables and the row readers' host memory (HostRows) stay freed, but what
kernels read of them is private memory, locked and registered. The timings below are of the versions before that.

How they merge: every part but these applies to the base by itself. The token rows need the
ends of the tables; the shared early buffers need the cache rows in them; the lent host memory
needs both of those. The position tables only touch the same lines as the token rows. All parts
in the order above give the branch.

Some of this memory is the kernel's page cache afterwards, not free: the token table (1,262 MiB
in its file, all read after the first prompt), the position tables and the program copies.
`MemAvailable` counts most of that as available. If the kernel took pages of the token table
back, the GPU would wait 0.3 to 1 ms for a row; the timed boots show whether it happens.

## Runs

All on spark-0014, in the image `spark-ds41f:exp-candidate-91-r6`.

Boots for the memory lists, with 5,100 slots so that the lists themselves have memory:

| boot | commit | lowest MemAvailable while serving | captures | capture memory |
|---|---|---:|---:|---:|
| `heap-base` | r10's package | 10.18 GiB | 52 | 1.80 GiB |
| `heap-change` | `c0f577cb541` | 12.85 GiB | 28 | 1.59 GiB |

| `heap-programs` | + program copies | 13.60 GiB | 28 | 1.55 GiB |
| `images` | + the driver's images of the programs | 13.49 GiB | 28 | 1.55 GiB |
| `shared-buffers` | + a new search for the programs, shared ring buffers | 13.62 GiB | 28 | 1.55 GiB |
| `sharing` | + shared early buffers, display memory, tokenizers | 13.61 GiB | 28 | 1.55 GiB |
| `tensors` | the same | 13.73 GiB | 28 | 1.55 GiB |
| `reads` | + 16 KiB reads | 13.73 GiB | 28 | 1.55 GiB |
| `tensors-2`, `owners` | the same, short requests only | 14.22 GiB (`owners`) | 28 | 1.55 GiB |
| `all-parts` | `b732f09efa0`, every part; two prompts of 120,000 tokens besides | 14.48 GiB | 28 | 0.97 GiB |

The column is what `client.py` saw; the lists read after it take up to 1.4 GiB more for
themselves. MemAvailable varies by about 0.1 GiB between boots of one build, so small parts are
sized by the process's own memory. `sharing` ran two prompts of about 120,000 tokens besides, as
did `images`; the others did not. `tensors` and `reads` tried to list the GPU tensors and got
nothing: the engine freezes its objects, and a test of their types woke a lazy module.

The number of slots for the timed boots, from `all-parts` before any of them ran: on the prompts
of 400 to 3,500 tokens it leaves 14.67 GiB at the lowest against 10.18 for `heap-base`, and while
starting 14.17 against 10.71. The base serves 5,472 slots, so about 4.0 GiB would be its lowest.
5,730 slots leave about 4.2, and about 3.7 while starting, where the guard stops at 3. That is
258 more slots than the base. 563 of them, not 526, have memory between long prompts only.

`base-0` (r10, 5,472 slots, `a20a9c5180e`) was stopped by the memory guard after six timed
requests: `heap.py` held a copy of the heap while the engine served. Its numbers do not
count. The tool now reads in pieces and only runs in boots with fewer slots.

What the engine's host memory holds (found with `heap.py` and `areas.py`):

- The mostly-zero area is the Engram row reader's: two buffers of 192 MiB for rows on
  their way into the row cache, zeroed at the start and nearly never used, beside the row
  caches (2 x 64 MiB), the readers' io_uring buffers (2 x 32 MiB) and the lanes' (4 x 16).
- 882 MiB are compiled GPU programs: 1,249 copies of 782 different ones (430 MiB). Most
  are torch's and cuBLAS's own, loaded whole at an operation's first use.

Reading token rows from a mapping of the checkpoint file (`mapped_table.py`): as fast as
GPU memory once the rows are in the page table and marked as used (5 rows 20 us, 4,096
rows 0.6 ms). A row that is not there costs the GPU 0.3 to 1 ms. `MADV_POPULATE_READ`
alone does not avoid that (4,096 rows: 355 ms after it); loads by the CPU do.

The engine's GPU tensors (`tensors-2`) add up to what PyTorch has allocated: nothing is held
twice. Two things there were not needed in GPU memory: the rotary position tables (2 x 256 MiB
for a million positions) and, in host memory, the rows of the largest prompt chunk (2 x 198 MiB).

- Rotary kernel with its table in a file (`position_rows.py`): the same time as in GPU memory
  within 1%, for 1 to 32,768 rows, with a warm and a cold L2.
- Gather of Engram rows from ordinary memory instead of page-locked (`gather_rows.py`): the same
  within 1% for 1 to 24 and for 32,768 tokens, 4 to 6% slower for 4,096 (0.02 ms). The reader's
  thread writes the rows more slowly: 3.8 against 1.8 us for 5 tokens, 8.4 against 2.8 for 24,
  about 0.79 against 0.77 ms for 4,096. That is one table; a step has two. The CPU zeroes the
  192 MiB in 4 ms with huge pages and in 27 ms without.

API server: a tokenizer renderer took 53.5 MiB and now 34.3, the first prompt 204 MiB and now
57. The whole process went from 1,083 to 917 MiB when measured alone, but from 0.98 to only 0.94
GiB in the engine's boots.

## With 64 KiB pages (the `tp1` profile, not measured yet)

Read from the code. `node.sh COMMIT` makes the measurement on one node, in about 95 minutes: unit
tests, the two timings that depend on the page size, a boot without the change, a short one that
sizes the slots, and the other three. It uses candidate-91 r10, as here. That profile
serves 5,640 slots and keeps weights in the display memory (1,968 MiB of it).

- **Ends of the tables, drafter's token table:** nothing to gain. The tables lie in the display
  memory there and give their ends back already.
- **Token rows:** the table leaves the display memory. The 947 MiB it had there should go to the
  head's 8-bit copy (631 MiB) and the drafter's 4-bit head (316 MiB), which are in ordinary memory
  now and take room in the display memory when there is any. To be checked in the first boot: the
  room left is close to nothing. The start's check of the display memory counted a table in its
  file as missing there; it now leaves it out. That check does not run in the profile for 4 KiB
  pages, so no boot here has tested it.
- **A row that is not in memory** brings 64 KiB with it instead of 12 (a row is 10 KiB). The table
  is read whole after the first prompt in both cases. `mapped_table.py` has to be run again.
- **Program copies:** only whole pages move to the file, so up to one page a program stays: at
  most about 75 MiB less for 1,188 programs, and programs below 64 KiB stay as they are.
- **Lent host memory:** 2 MiB pages come from `MADV_HUGEPAGE` with 4 KiB pages. With 64 KiB pages
  that call gives 512 MiB pages or none, so the memory is made of 64 KiB pages. Zeroing 192 MiB then
  takes a time that `gather_rows.py` has to show; it happens once at the start of a long prompt.
- **Position tables, row reader, graphs, tokenizers:** nothing depends on the page size. The reader's
  16 KiB are a size on the drive.
- **Network ports:** the 310 MiB of receive pages a port were read with 4 KiB pages. The driver
  sizes its buffers by the page, so the number there is not known, and two ports carry the ring.

So about 3.7 of the 4.5 GiB should be there too, some 210 slots. `size_slots.py` sets the number.

## The timed boots

`timed.sh` on 2026-12-28 from 19:10 UTC, commit `917ff6c7bd0`, alternating, 15 to 16 minutes each.
`base` is candidate-91 r10 with 5,472 slots, `slots` the whole change with 5,730. The files are in
`results/`; `compare.py results` prints all of it.

| decode from the first token, tok/s | base-1 | base-2 | slots-1 | slots-2 | change |
|---|---:|---:|---:|---:|---:|
| one request, prose | 17.22 | 17.21 | 17.53 | 17.61 | +2.1% |
| one request, code | 20.94 | 20.89 | 21.57 | 21.65 | +3.3% |
| one request, low-latency name | 27.65 | 28.02 | 28.60 | 28.54 | +2.7% |
| four requests, prose | 26.15 | 26.41 | 27.24 | 27.72 | +4.6% |
| four requests, code | 26.63 | 26.74 | 28.31 | 28.44 | +6.3% |
| after prompts of 400 to 3,500 tokens | 17.22 | 17.04 | 17.42 | 17.52 | +2.0% |
| after prompts of about 30,000 | 17.31 | 17.27 | 17.14 | 17.74 | +0.8%, within the spread |
| after prompts of about 120,000 | 16.81 | 16.72 | 16.98 | 16.84 | +0.9% |

| time to the first token, s | base-1 | base-2 | slots-1 | slots-2 | change |
|---|---:|---:|---:|---:|---:|
| one request, prose | 1.84 | 1.84 | 1.77 | 1.77 | -3.7% |
| one request, code | 1.55 | 1.56 | 1.45 | 1.46 | -6.5% |
| 400 to 3,500 tokens | 7.70 | 7.73 | 7.49 | 7.49 | -2.9% |
| about 30,000 tokens | 20.64 | 20.61 | 20.11 | 20.05 | -2.7% |
| about 120,000 tokens | 50.82 | 51.23 | 49.80 | 49.76 | -2.4% |

- **Reads from the drive** in decode: 4.8 to 7.3% less in the groups with one and four requests, the
  same within the spread after 120,000 tokens.
- **Lowest MemAvailable while serving:** 3.73 and 3.75 GiB without, 4.03 and 4.09 with; while
  starting 4.41 and 4.44 against 4.49 and 4.61.
- **Start:** 73 and 76 s without; 140 and 76 s with. The 140 s are the first boot of this code with
  this number of slots, whose log shows the kernels being compiled; the others found them all.
- **Answers:** the 46 to the usual name are identical in all four boots. The six to the low-latency
  name differ, and five of the six differ between `base-1` and `base-2` too: that name does not
  repeat its answers with or without the change.

## Conclusion

The rule is met: both boots with the change beat both without it in one-request decode, on prose
and on code, nothing is slower beyond the spread, and the answers of the usual name are identical.
Keep all parts. 258 more expert slots (4.7%), 221 of them for good and 37 between long prompts,
with 0.3 GiB more left over than before.

What these runs do not show:

- The speed of a single part. Only the sum was timed; the parts were sized by memory, and the ones
  that touch a kernel's input were timed alone in that kernel.
- Whether single decode steps wait for a token row from the file. No step was traced; the sum shows
  no loss.
- Other shapes. The row reader's parts and the tokenizers act on every shape and have only been run
  on one Spark here.
- 0.5 GiB: the boot with every part had 4.5 GiB more than the base on short prompts, the parts add
  up to 3.9 there.

The change to the start's check of the display memory came after these boots. Its unit test passes;
this profile does not use the check.

`exp/2026-12-28-memory-for-experts-r12` has the parts as one commit each on candidate-91 r12.

## Looked at and left

- **The exact output head** (947 MiB beside its 8-bit copy, 631). Using the head's own upper
  8 bits for the first pass instead of the copy loses 3.03 times as much a row (`head_planes.py`;
  118,170 of 129,280 rows reach the window's highest exponent, so scaling by row does not help).
  The rows left to refine would cost 0.4 to 0.5 ms a step for 37 slots, which give about as much.
  Exact rows from the drive would make log-probabilities and unscreened sampling wait 0.1 s.
- **The image encoder** (926 MiB) is already off the GPU until an image comes.
- **Prompt-chunk buffers and vLLM's scratch**: already lent between long prompts in the base.
- **A second copy of the routers** (146 MiB), scaled, for the read-ahead of the next layer. A
  separate scaling step would cost more than its 8 slots give. Branch
  `exp/2026-12-28-send-guesses-well` changes that code.
- **The staging of expert reads** (192 MiB, some 11 experts under way). Less of it would hold the
  drive's reads back. Slots that the drive writes directly would need none of it; branch
  `exp/2026-12-28-copies-during-prompts` tests such memory.
- **The API server's imports** (about 300 MiB for the configuration): they come with vLLM's own
  configuration, not with this package.
- **Unused network ports** hold about 1.8 GiB on a node (receive pages 310 MiB and firmware pages
  145 MiB a port). Fewer receive queues (`ethtool -L PORT combined 1`) should free about 1.2 GiB.
  Not tried: it is a setting of the node, for the owner to decide.
