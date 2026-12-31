# First text entry from the embedding table

Candidate 92 at `180101ae333ce509baf7d058a40641c393ccdbad`, Flash-1214
`8108c1f477ea07125394e8be834696f6f9b13cfe`. Vary only the computation of
the first attention entry for unmodified token embeddings. Later layers,
routing, BOS handling, cache policy and sampling stay as configured.

## Profiles

* [Text control](tp4-text.json) keeps the usual runtime projection.
  All three profiles set the image limit to zero. On the regular vision
  profile the runner supplies embeddings for text too, which makes the
  guarded optimization fall back even on plain text.
* [Math](tp4-math.json) folds the four identical streams in FP64, computes
  the coefficients and 20 balancing iterations during loading, then stores
  24 FP32 values and the high and low parts of the inverse RMS. The hot
  path looks them up and uses the existing block-32 cast. It keeps the
  rounding residual around BF16 midpoints.
* [Reference](tp4-reference.json) uses the full four-stream FP32 projection
  with TF32 disabled and fixed groups of 256 vocabulary rows. Changing the
  reduction shape can change the last bits of the FP32 program.

Both options require replicated embeddings and the Flash mHC parameters.
The table is local to the loaded weights. The original embedding ID indexes
it even when the BOS routing ID differs. A zero row covers padding.
Supplied embeddings, adapters and resumed computation retain the normal
entry. These profiles are experimental. The existing suite references and
promoted recipe stay unchanged.

## Operator checks

[Raw samples](operator-runs.json) include all three full-vocabulary screens
and both graph runs. The input is the frozen 256-sequence Sonar corpus
`edcd1f66a2b7303ab4ca1431f0e34aaedd6ceda9b5acf835b377f86a49b7dc30`.
The screens use the first occurrence of each of the 8,193 distinct IDs
in 77,430 tokens. The independent computation materializes all four
streams and rounds FP64 directly to BF16. It checks the resulting block
scales and FP8 codes separately.

| Mode | Mean absolute coefficient error vs FP64 | Unequal after rounding FP64 to FP32, of 196,632 | Unequal BF16 values vs FP64 | Mean absolute coefficient error vs FP32 |
|---|---:|---:|---:|---:|
| Usual | 4.4182e-8 | 179,980 | 512 | 4.4785e-8 |
| Math | 3.7086e-9 | 0 | 0 | 1.6086e-8 |
| Reference | 1.6632e-8 | 168,268 | 473 | 7.7056e-13 |

The FP32 control differed from the FP32 calculation at 15 coefficients
(maximum 5.96e-8). The last token of the distinct-ID run was a one-row
batch. All normalized BF16 values matched that control. Across all
129,280 vocabulary rows, each math screen had zero differences in
661,913,600 normalized BF16 values, their FP8 codes and 20,684,800 scales.
All three table hashes agreed. Each unpadded table used 13,445,120 bytes,
with 104 more bytes for the runtime pad. Peak allocated growth during the
table screen was 109,423,616 bytes. Builds took 371, 377 and 388 ms.

| Local rows and output | Usual median µs, three screens | Math median µs, three screens |
|---|---:|---:|
| 1, FP8 | 44.91 / 42.74 / 40.99 | 20.42 / 20.01 / 19.38 |
| 512, FP8 | 349.80 / 220.71 / 229.45 | 150.42 / 136.33 / 142.18 |
| 4,656, BF16 and FP8 | 1,564.57 / 1,558.47 / 1,597.67 | 1,422.88 / 1,439.29 / 1,487.61 |

On one GB10 the 512-row graph replay used 7.49 and 7.88 mJ per call
for the usual path and 4.14 and 4.40 mJ for math. Each run used ABBA
order, 3 seconds per arm, 200 ms GPU power samples and the final two
seconds for averaging. These estimates omit host power and distributed
overlap. They apply only to this operator.

## Reproduction

The verified package tree was
`d7344e2240a6c8203d76682044e4f5f417a3ec4dbd2fe4a6a220f753c0dec365`.
The four ranks used image
`sha256:ee1818bb94fb284f9d7d289c7525f03af2c623a31187bfe299ca7f9dd5876d0c`,
built from `d4a963138572e1cfec17c9f56fdf0eb20b8d0019`.
The experiment initially pinned that image in its overlay. The candidate
now owns the same package and image pins. The model inputs below are
read-only checkpoint shards 2 and 3. The corpus JSON contains the
`id`, `prompt_ids` and `output_ids` for each sequence.

```sh
E=experiments/2026-12-31-embedding-mix
P=$E/tp4-math.json
bin/spark doctor
bin/spark --cluster-config "$P" doctor
bin/spark --cluster-config "$P" build prepare
bin/spark --cluster-config "$P" build check
python3 -B -m unittest discover -s tests -p 'test_*.py'
bin/spark --cluster-config "$P" build image --apply
git diff --check
```

With the prepared sources or the installed package on the image's Python
path, run the three probes from the experiment folder. For the installed
tests, use the package directory.

```sh
python3 check_entry.py /shard2.safetensors /shard3.safetensors
python3 screen.py /shard2.safetensors /shard3.safetensors
python3 control.py /shard2.safetensors /shard3.safetensors /work/input/seq.json
python3 control.py /shard2.safetensors /shard3.safetensors --vocabulary
cd /opt/spark-ds41f/candidate/spark_ds41
python3 -m pytest -q -p no:cacheprovider --disable-warnings -rfs --tb=short \
    tests/kernels/test_deepseek_v41_tilelang_embedding_mix.py \
    tests/kernels/test_deepseek_v41_tilelang_embedding.py \
    tests/kernels/test_deepseek_v41_tilelang_mhc.py tests/test_cluster_features.py
```

The first entry check failed when two TileLang source annotations competed.
Sharing one annotation with the cast fixed it. An initial test collection
lacked the pinned vLLM source on the Python path. With the path fixed, 21
focused tests passed. Host checks initially used a three-node map, then
caught mapped views going directly to the GPU and a missing release-test
registration. The corrected four-node setup, explicit clones and registered
test passed the host suite (1,400 total, two skips). Release selection
accounted for all 358 files, 258 in the gate and 100 excluded. The installed
image passed all 380 selected tests with 12 warnings. The first two screens
preceded the fixture clone change. The last used the checked revision.
