# Mangled copied paths under speculation: the WO row band on one replayed request

## Question

RealMark RIPAL on tp4-ring (`experiments/2026-12-10-ripal-c4-verification`,
`experiments/2026-12-10-ripal-copy-drafts`) mangles the `read_file` path the model copies
from the previous `search_records` result, about one call in nine at four streams, and
only with speculative decoding: `file</-3.jsonl`, `file--3.jsonl`, `filefile-5.jsonl`,
`file<|im_start|>File-4.jsonl`, a path cut at `file`. No-spec runs mangled none of 64.
It happens at temperature 0 too, so verification commits the target's own wrong token:
the target's prediction right after `file` is broken on speculative steps.

One request carries it in nearly every speculative run: C=4 lane 3, task 2, a
77,550-token prompt. 19 of 21 speculative runs mangled it (temperature 0 included); all
four no-spec runs, including temperature 0 on the identical prompt, wrote it correctly.

[#1252](https://github.com/christopherowen/spark-ds41f/issues/1252) reported the same
class of damage on 1120 tp4-ring and tracked it to `VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=10`
with an on/off A/B; it was closed after a clean rebuild, and its prepared A/B
(`experiments/2026-11-21-prefetch-band-long-copy`, not committed) never ran. The band is
still set on tp4-ring in 1126, 1209 and candidate-82. It applies to forwards of 17 to 32
rows: copy-draft steps reach it at one stream, DSpark steps at four (4 x 6 rows), no-spec
steps never.

## Base and variable

- Base: candidate-82 r11 (`7d9233a6782`, image `spark-ds41f:candidate-82-r11`,
  `candidate-82/tp4.json`).
- One variable: `VLLM_DS41_L2_PREFETCH_WO_BANDS`, `17-32=10` (candidate-82) against unset
  (`tp4-c82-noband.json`: the same profile with the variable unset).

## Workload

`rebuild.py` rebuilds the request body from the RIPAL telemetry of
`ripal-c4-verification/no-spec-t0.json` (every request's message count checked against the
recorded `context_messages`); `replay.py` sends it at temperature 0, streamed, alone and as
four concurrent copies, and prints each `read_file` path.

```sh
python3 -I rebuild.py results/private/realmark/ripal-c4-verification/no-spec-t0.json c=4 3 77550 /tmp/c/knife-77550.json
python3 -I replay.py /tmp/c/knife-77550.json --rounds 3 --copies 1 --label c1
python3 -I replay.py /tmp/c/knife-77550.json --rounds 3 --copies 4 --label c4
```

## Runs

Pending.

## Conclusion

Pending.
