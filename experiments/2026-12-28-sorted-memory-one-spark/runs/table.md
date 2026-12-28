| | without, boots 1 and 4 | with, boots 2 and 3 | change | |
|---|---:|---:|---:|---|
| prose, 1 request: decode, tok/s | 17.26 / 17.26 | 17.30 / 17.26 | +0.12% | both faster |
| code, 1 request: decode, tok/s | 20.95 / 20.97 | 20.98 / 20.94 | +0.00% | overlap |
| both, 1 request: decode, tok/s | 18.93 / 18.93 | 18.96 / 18.92 | +0.07% | overlap |
| prose, 4 requests: decode, tok/s | 26.32 / 26.39 | 26.35 / 26.32 | -0.06% | overlap |
| code, 4 requests: decode, tok/s | 27.00 / 27.16 | 27.06 / 26.99 | -0.19% | overlap |
| both, 4 requests: decode, tok/s | 26.66 / 26.77 | 26.70 / 26.65 | -0.12% | overlap |
| prompts of 29K and 32K tokens: first token, s | 16.467 / 16.452 | 16.492 / 16.570 | +0.43% | both slower |
| prompts of 119K and 124K tokens: first token, s | 45.546 / 45.492 | 45.416 / 45.514 | -0.12% | overlap |
| short prompts, 1 request: first token, s | 1.704 / 1.709 | 1.708 / 1.710 | +0.15% | overlap |
| short prompts, 4 requests: first token, s | 4.048 / 4.059 | 4.050 / 4.030 | -0.35% | overlap |
| 1 request: read from the drive, GB per group | 130.26 / 130.18 | 130.09 / 130.14 | -0.08% | both faster |
| 4 requests: read from the drive, GB per group | 456.01 / 454.77 | 453.65 / 453.94 | -0.35% | both faster |
| long prompts: read from the drive, GB per group | 272.88 / 274.14 | 274.40 / 273.58 | +0.18% | overlap |
lowest memory available, GiB: {'without-1': 3.63, 'with-1': 3.59, 'with-2': 3.62, 'without-2': 3.6}
40 answers a boot; the same in all four boots: True
  with-1: 0 differ from without-1
  with-2: 0 differ from without-1
  without-2: 0 differ from without-1
