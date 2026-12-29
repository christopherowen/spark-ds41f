# Two small programs: a GPU read that does not end, and wrong words

Each is one file, needs only the CUDA toolkit, and shows one fault of GPU kernels that read ordinary host memory on a DGX Spark with 64 KiB pages.
They read and write only their own memory and one small file, send nothing anywhere and need no root rights. Expect a frozen GPU for about five seconds
with `hang`. Do not run them beside an engine.

```
nvcc -O2 -std=c++17 -o hang hang.cu && ./hang /tmp          # /tmp or any other folder
nvcc -O2 -std=c++17 -o wrong_words wrong_words.cu && ./wrong_words 15
```

## What they print

| Program | Output on `dgx3` | Exit |
| --- | --- | ---: |
| `./hang FOLDER` | `still reading after 5 s: fork()`<br>`page size 65536: the kernel read 42 after 5269.298 ms` | 1 |
| `./hang FOLDER touch` | the same read ends after 0.010 ms | 0 |
| `./wrong_words 15` | 4 of 421 launches read wrong words, 1,952 words in all; a second run: 2 of 539, 2,112 words | 1 |
| `./wrong_words 15 locked` | 0 of 9,122 launches | 0 |

`wrong_words` depends on chance: a run without a wrong word does not show that a machine is safe. Give it more seconds.

## What they show

- **`hang`:** the kernel reads a page of a mapped file that is in memory but not yet in the process's page table. The driver maps the page, but the
  GPU goes on faulting on it until something flushes the process's address translations. Here a `fork()` does that after five seconds. If the CPU reads the
  page first (`touch`), nothing goes wrong.
- **`wrong_words`:** the kernel reads private memory that nobody writes, while Linux clears the pages' accessed bits. Some reads return words from another
  place of the same page. With `mlock` Linux does not clear the bits.

The likely cause, from the driver's published source: after a read fault it flushes the GPU's address translations only on hosts with 4 KiB pages
(`uvm_ats_faults.c`). See "Host memory that kernels read" in `../README.md` for the evidence and for what we do instead.

## Where this was run

`dgx3`, 28 December 2026: DGX Spark, Linux 7.0.0-1027-nvidia-64k (64 KiB pages), NVIDIA driver 580.196.07, Ubuntu 24.04.5, nvcc 13.5.79,
system firmware 5.36_0ACUM027 (06/12/2026), GPU VBIOS 9A.0B.2D.00.00. Neither program was run on a kernel with 4 KiB pages.
