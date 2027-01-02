# Use the optional profile and reproduce the OCR comparison

## Use Vision 4096 on a switched TP4 site

`vision-high-detail.json` extends the current switched TP4 recipe. It
adds `--hf-overrides '{"vision_max_n_token":4096}'` while inheriting the
site's image-count and decoded-media limits. The base recipe continues
to use the checkpoint's default budget.

```sh
bin/spark --cluster-config experiments/2026-12-25-vision-small-text-ocr/vision-high-detail.json render dgx1
bin/spark --cluster-config experiments/2026-12-25-vision-small-text-ocr/vision-high-detail.json cluster start
```

Run these from the repository root. Replace `dgx1` with a node name
from your site map. The second command prints the coordinated start plan.
To use another qualified site profile, point `extends` to that profile.
If the profile already sets `--hf-overrides`, use `serve_options` to
merge the field into the existing JSON value.

## Generate the same fixtures

The checked sources render synthetic tables with Chromium at DPR 1. No user
data or screenshots are needed. The measured set comprises 192 PNGs.
It combines six tables, eight font sizes from 6 to 24 pixels, and four
frame sizes (896×384 crop, Full HD, QHD and 4K). The Russian and English
words, prices and codes are generated deterministically.

Use Python 3.12, Playwright 1.63.0 (Chromium headless shell 153.0.8010.12 was
verified), and the Liberation Sans, DejaVu Sans and Liberation Mono fonts.
On Debian and Ubuntu the font packages are `fonts-liberation` and
`fonts-dejavu-core`. A reproducible invocation from this directory follows.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
.venv/bin/python generate_fixtures.py --out .
```

The runner checks all hashes against the archived request order in
`fixture-order.json`. It sends one image per independent request and scores
the 24 cells by exact match after trimming surrounding whitespace and NFC
normalization. It counts missing or malformed cells as misses. It makes no
server changes.

## Reproduce the r10g sweep

The recorded results use the candidate revision pinned in `base.json`.
From the PR checkout, create a separate tree for that revision and copy
the shared serving profile and three arm overlays into it.

```sh
git fetch https://github.com/christopherowen/spark-ds41f.git 9192e5d2e863759b835fc834c879cbf091f1c9e1
git worktree add --detach ../spark-ds41f-ocr-r10g 9192e5d2e863759b835fc834c879cbf091f1c9e1
ocr=experiments/2026-12-25-vision-small-text-ocr
mkdir -p "../spark-ds41f-ocr-r10g/$ocr"
cp "$ocr"/benchmark-r10g.json "$ocr"/vision-[124]*.json "../spark-ds41f-ocr-r10g/$ocr/"
```

Build and deploy the candidate normally for the target topology with
4 KiB host pages. The arms inherit `benchmark-r10g.json`, which records
shared settings including 16 sequences, 16,480 batched tokens, 10.5 GiB
KV per rank, disabled NVMe KV offload, and the 192-image server limit.
The archival run used a direct mount of the same pinned checkpoint and
a local API alias. These profiles use the recipe's snapshot mount and
`deepseek-v4.1-flash` alias. From the candidate checkout, inspect the
effective model and serving arguments before the coordinated start.

```sh
bin/spark --cluster-config experiments/2026-12-25-vision-small-text-ocr/vision-4096.json render dgx1
bin/spark --cluster-config experiments/2026-12-25-vision-small-text-ocr/vision-4096.json cluster start
```

Run the client from the experiment directory in the PR checkout after
the candidate is serving with the selected budget. Choose a quiet slot
for latency measurements. The client warms up with one unscored 4K request
and then sends the same 192 cases serially. Results include the original
answer text, parsed rows, exact cell matches and end-to-end latency.

```sh
.venv/bin/python run_ocr.py --base-url http://127.0.0.1:8000/v1 \
  --model deepseek-v4.1-flash --budget 4096 --profile vision-4096.json \
  --out observed-4096.jsonl
```

Repeat for 1024 and 2048 on the corresponding instances.

The client verifies that the requested budget equals the selected
profile's explicit override. Compare the active server's arguments
with the rendered profile before measurement. An interrupted series
retains its completed records and the failed request under a unique
`.partial.*` path. Retry with the same `--out` to start a fresh series.
A successful series writes the requested destination once.

Verify the archived scores from the original answer text offline.

```sh
python3 run_ocr.py --rescore runs/ocr.jsonl
```

Run each arm on a fresh engine process for the independent sweep and keep each sweep's receipts separate. The repeat archive can be rescored with `python3 run_ocr.py --rescore runs/ocr-repeat.jsonl`.
