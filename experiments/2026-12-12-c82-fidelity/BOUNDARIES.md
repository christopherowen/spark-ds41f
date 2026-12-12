# Which of the five reductions are FP32?

The [real TP4 RIPAL test](SUMS.md) exercised FP32 accumulation at
all five sites in arm `111`. It still rounded intermediates before
selection, normalization and residual mixing. The [joint TP4 replay](FIVE.md)
subsequently delayed these five groups of casts together. It had
two exact submissions in seven, the same count as stock and one
more than 111. Across 48 submissions stock and the late-rounding
arm each passed six.

The checked-out package digest was
`6d1b99bea2ff2804a49285859de9f8e120faf9fd4f27656409bfbebb20d54cdc`,
matching the image label. Three bits cover WO-B, expert outputs and
their rank sum. The 32-head score below is the sparse indexer's choice
of positions. WO-B projects the attention result and cannot undo a
different choice of positions in that layer.

| Site | Arithmetic in 111 | Where precision is still lost |
| --- | --- | --- |
| [Router](../../packages/spark_ds41/spark_ds41/tilelang/router.py) | FP32 dot partials, logits and routing scores. Decode folds split-K in shard order. | Inputs still have their stored precision. Rounding logits to BF16 was a sensitivity control. |
| [Expert W2 and TP sum](spark_tp4_sums.py) | The last two bits keep routed and shared projections and the rank sum in FP32. | The final sum becomes BF16 before mHC. Activations and packed weights retain the checkpoint formats. |
| [32-head sparse indexer](../../packages/spark_ds41/spark_ds41/tilelang/indexer.py) | Each rank holds [all 32 index heads](../../packages/spark_ds41/spark_ds41/model/attention.py). Each dot and the ordered sum use FP32. | The dot, per-head weight, weighted contribution and final score are rounded to BF16. Top-k sees the rounded scores. |
| [Compressor RMSNorm](../../packages/spark_ds41/spark_ds41/tilelang/compress.py) | FP32 square sum, inverse RMS and scaling. | Layer 20 uses a BF16 projection result. The ratio-two sources pool in FP32 and cast the pooled value to BF16 before normalization. |
| [mHC stream collapse](../../packages/spark_ds41/spark_ds41/tilelang/mhc.py) | Four weighted contributions accumulate in FP32. | The collapse becomes BF16 before its sum of squares. The stream update also writes BF16. |

The shipped 1017 `inference/model.py`, SHA-256
`e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d`,
uses FP32 within RMSNorm (288–293). The compressor uses BF16 for
ratio one, and explicitly casts the pooled tensor back to the input
dtype before RMSNorm for ratio two (445–485). `hc_pre` casts the
collapse before the following normalization (959–962 and 983–994).
A wider input can be closer to an unrounded calculation while
departing from the shipped model. Also, 65,504 is the FP16 limit.
BF16 can represent 65,536 exactly and has a maximum near 3.39 × 10³⁸.
That proposed overflow threshold cannot explain the original NaN.

The [older CPU exercise](NUMERICS.md) deliberately rounded groups of
eight heads and deliberately narrowed router logits. It did not show
that r20 performs those operations. Its source count of five is a
count of changed positions in the direct top 512, separate from the
pool of eight-position blocks and downstream selection.

## Isolating the remaining casts

Base `5f49c2a0b525cbb4452d8d712a641d7fb4f4fbcc`, measured at
`a0998ae01247c5693d5dd79b534a83a96923005d`. Use the same input
operands for each comparison. `ripal_boundaries.py` uses the
last four preceding IDs per site from the [word packet](SUMS.md).
The 15 windows have 13 distinct final embeddings. They are normalized
embedding stimuli, **not captured hidden states**. The mHC check uses
the four vectors with fixed unequal weights. The indexer uses
deterministic synthetic E2M1 queries and keys at unit scale with real
layer-20 head projections. Each row has 32,768 positions. The checks
are separate, without propagation to the next layer or generation.

For the three normalization checks the comparison is with FP64 on
the same operands, rounded to BF16 **after** normalization. Count
element mismatches. The wide calculation defers only the cast of the
normalization input. No alternative is used for serving.

| Controlled calculation | Elements | Changed outputs | Standard vs FP64 | Wider vs FP64 |
| --- | ---: | ---: | ---: | ---: |
| Layer 20 ratio-one compressor | 7,680 | 2,074 | 2,075 | 3 |
| Layer 14 ratio-two compressor | 7,680 | 2,077 | 2,076 | 5 |
| Four-stream collapse and layer 20 attention norm | 76,800 | 19,672 | 19,684 | 14 |

Count membership changes against the FP64 top 512 across 15 rows.
There are 7,680 selected positions. Each replacement counts once.
Resolve ties by earlier position. For a separate source-block control,
retain 2,048 blocks of eight, pinning the newest block.

| Indexer calculation | Top-512 replacements vs FP64 | Replacements vs standard | Changed blocks vs standard |
| --- | ---: | ---: | ---: |
| BF16 between stages, FP32 head sum | 51 | 0 | 0 |
| Keep only the final score in FP32 | 31 | 35 | 46 |
| FP32 through dot, head weight, contribution, sum and selection | 0 | 51 | 77 |

Keeping only the final score changed choices solely within ties under
the standard scores. Widening all stages produced strict exchanges in
10 of 15 rows. The layer-0 router changed no top-six sets on splitting
the FP32 dot four ways. Artificially narrowing logits changed one set.
For the expert width and TP sum, the [fixed-activation comparison](NATIVE.md#independent-numerical-comparison)
already measures all 40 layers on eight product inputs.

There is evidence that the extra casts affect decisions. There is
no monotonic relationship established between a smaller local
rounding error and a correct tool submission. The [follow-up](FIVE.md) carried FP32 through the indexer's candidate pruning
and tie-breaking, both compressor paths, mHC input normalization and
the attention and expert handoff to residual mixing. A BF16 score
buffer or a BF16 collective input would defeat that control.

## Procedure

On DGX1 use the [same private paths](SUMS.md#reproduce-the-offline-checks)
and `SNAP` from the live procedure. Run from a clean client checkout.
There is no GPU, network or service access inside either container.

```sh
umask 077
cd "$W"
rev=a0998ae01247c5693d5dd79b534a83a96923005d
test "$(git rev-parse HEAD)" = "$rev"
image=sha256:44095fcbd8bf12cecf084e1747268bbbf5e0703014e2b4858532b9f47d2956cd
set -C
for label in casts repeat; do
    test ! -f "$HOME/spark-hold.json"
    awk '/^MemAvailable:/{print "MemAvailable before", $2, "KiB"; if ($2<12582912) exit 1}' /proc/meminfo
    set --
    for n in 00002 00003 00017 00023; do
        file=model-$n-of-00048.safetensors
        set -- "$@" --mount "type=bind,src=$(readlink -f "$SNAP/$file"),dst=/weights/$file,readonly"
    done
    docker run --rm --pull=never --runtime=runc --network none \
        --user "$(id -u):$(id -g)" --cpus=1 --memory=3g --memory-swap=3g \
        -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
        -v "$W/$E":/probe:ro -v "$D/word-inputs.json":/cases.json:ro \
        -v "$SNAP/model.safetensors.index.json":/weights/model.safetensors.index.json:ro "$@" \
        -w /tmp --entrypoint python3 "$image" -B -I /probe/ripal_boundaries.py /weights /cases.json \
        >"$D/$rev-$label.json" 2>"$D/$rev-$label.stderr" || { tail -12 "$D/$rev-$label.stderr" | cut -c1-173; exit 1; }
    grep MemAvailable /proc/meminfo
done
cmp "$D/$rev-casts.json" "$D/$rev-repeat.json"
sha256sum "$D/$rev-casts.json"
tail -1 "$D/$rev-casts.json"
```

Both outputs matched byte for byte with SHA-256
`2f4a2d1c440b23a22292c995b73d9dff85dbf29f7fd443b829a4416ce3fbf159`.
System memory available before and after each run was 18,686,272 and
18,011,712 KiB, then 18,011,712 and 17,268,992 KiB.
