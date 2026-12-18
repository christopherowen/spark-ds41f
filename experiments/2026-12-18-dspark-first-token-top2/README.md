# Sampling the first DSpark token

If the target spreads mass across two likely tokens, always proposing the
first can waste a round. Sample once from the two logits DSpark already
has, then run the remaining Markov steps from that token. This can also
lose acceptance when the target is sharply peaked.

The first-step acceptance probability is `min(1, P(x) / Q(x))`.
On rejection, x has no residual mass. The only other score that can
change is y, with weight `max(P(y) - Q(y), 0)`. This is the sampling
rule of [Leviathan et al. (2023)](https://proceedings.mlr.press/v202/leviathan23a.html)
specialized to a two-token proposal. The first-token choice is the experiment.

Merge the key in candidate.json into the existing additional config. The
default stays off. The draw uses the TP2 sharded Markov path with a next
embedding, target temperature 1 and no pending copy offer. A copy can win
on expected yield, so eligibility is decided before drawing. Verification
uses the request slot and anchor position, including in packed batches.

Run from the repository root:

    python -B -m unittest discover -s tests -p test_dspark_first_token.py -v

The CPU reference enumerates 153 target distributions and nine proposal
splits. It checks the first marginal only. The first run hit log(0) in
the reference for a point mass, now covered explicitly.

Before promotion, test both shards, slot reuse, mixed temperatures, zero
and full cuts, sink alternates and copy offers. Check output frequencies
with adaptive verification. Compare two candidate boots to the same
recorded TP2 suite at concurrency 1, 2 and 4, keeping all other settings
fixed. Look for repeatable decode gains beyond run variation without
regressing prefill, tail latency or output integrity.
