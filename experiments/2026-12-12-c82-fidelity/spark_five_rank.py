"""FP32-safe top-k for the TP4 joint rounding experiment, including candidate publication."""
import os

import torch

from spark_five import require


def best(scores, count):
    """Return scores and indices ordered by position. Exact ties prefer the lower index."""
    n = scores.shape[-1]
    require(n < 2**30 and scores.dtype == torch.float32, "invalid ranking input")
    # Monotone signed key for finite IEEE float and infinities, low bits
    # preferring the first position. Treat both signs of zero identically.
    bits = scores.view(torch.int32)
    order = bits ^ ((bits >> 31) & 0x7fffffff)
    order.masked_fill_(scores == 0, 0)
    key = order.long().mul_(1 << 30)
    key.sub_(torch.arange(n, device=scores.device))
    chosen = key.topk(min(count, n), sorted=False).indices
    picked = chosen.sort().values
    return scores.gather(1, picked), picked


def select(scores, lengths, topk, *, candidates=None, publish=False):
    """Scores outside each extent must be -inf. No rounded max or candidate score."""
    n = scores.shape[1]
    dev = scores.device
    blocks = counts = None
    if publish:
        require(n % 8 == 0 and candidates is None, "invalid candidate source")
        groups = scores.view(len(scores), -1, 8).amax(-1)
        last = ((lengths.long() - 1) // 8).clamp_min(0).unsqueeze(1)
        pinned = groups.new_full(lengths.shape, torch.inf).masked_fill_(lengths <= 0, -torch.inf)
        groups.scatter_(1, last, pinned[:, None])
        values, idx = best(groups, 2048)
        valid = values != -torch.inf
        blocks = idx.int().masked_fill_(~valid, -1)
        counts = torch.where(lengths > 0, (valid.sum(1) - 1) * 8 + (lengths - 1) % 8 + 1, 0)
        if blocks.shape[1] < 2048:
            blocks = torch.nn.functional.pad(blocks, (0, 2048 - blocks.shape[1]), value=-1)
        # Ascending block ids preserve the tie order within the reduced pool.
        pos = (idx[:, :, None] * 8 + torch.arange(8, device=dev)).flatten(1)
        scores = scores.gather(1, pos)
    elif candidates is None and n >= 32 * topk and n % 32 == 0:
        # A top-k position necessarily lies in the top-k block maxima,
        # including ties when each ranking prefers the lowest index.
        _, idx = best(scores.view(len(scores), -1, 32).amax(-1), topk)
        pos = (idx[:, :, None] * 32 + torch.arange(32, device=dev)).flatten(1)
        scores = scores.gather(1, pos)
    else:
        pos = None
    values, idx = best(scores, topk)
    if candidates is not None:
        idx = candidates.gather(1, idx // 8) * 8 + idx % 8
    elif pos is not None:
        idx = pos.gather(1, idx)
    ids = idx.int().masked_fill_(values == -torch.inf, -1)
    if ids.shape[1] < topk:
        ids = torch.nn.functional.pad(ids, (0, topk - ids.shape[1]), value=-1)
    return ids, blocks, counts


class FullPlan:
    """Retain the existing packed load and MMA. Bound memory by slicing rows, never context."""

    def __init__(self, width, page_size, *, topk=512, candidates=False, candidate_blocks=False):
        from spark_ds41.tilelang import indexer as ix
        self.width = width
        self.page_size = page_size
        self.topk = topk
        self.candidates = candidates
        self.publish = candidate_blocks
        self.score = ix._make(ix._score_call(width, page_size, candidates))
        self.seen = set()

    @staticmethod
    def calls(width, page_size, *, topk=512, candidates=False, candidate_blocks=False):
        from spark_ds41.tilelang import indexer as ix
        return [ix._score_call(width, page_size, candidates)]

    def scratch_specs(self, rows):
        return (((min(rows, max(1, (16 << 20) // self.width)), self.width), torch.float32),)

    def run(self, q_packed, q_scales, weights, pool, page_table, lengths, active,
            candidates=None, candidate_lengths=None, *, out=None, candidate_out=None,
            candidate_out_lengths=None, scratch=None, score_width=None):
        from spark_ds41.tilelang import indexer as ix
        arm = os.environ["SPARK_DS41F_RIPAL_ROUND"]
        expected = torch.float32 if arm == "after" else torch.bfloat16
        require(weights.dtype == expected, f"index weights {weights.dtype}, expected {expected}")
        require(self.candidates == (candidates is not None) and self.publish == (candidate_out is not None),
                "index mode mismatch")
        if not torch.cuda.is_current_stream_capturing() and not self.seen:
            self.seen.add(arm)
            print(f"FIVE_INDEX {arm} candidate={self.candidates} publish={self.publish} "
                  f"width={self.width} weight={weights.dtype} scores=fp32", flush=True)
        rows = q_packed.shape[0]
        if out is None:
            out = torch.empty((rows, self.topk), dtype=torch.int32, device=q_packed.device)
        if not rows:
            return out, None
        scratch, = ix._take(scratch, self.scratch_specs(rows))
        nbytes = ix.page_bytes(self.page_size)
        k = pool.view(torch.int8)[:, :nbytes]
        scale = pool.view(torch.uint32)[:, :nbytes // 4]
        q = q_packed.view(torch.int8)
        qs = q_scales.view(torch.uint32).reshape(rows, -1)
        width = self.width
        if not self.candidates and score_width is not None:
            # Eager prefill supplies the live context upper bound. Decode
            # and captured graphs always use the full allocated width.
            width = min(width, ((max(1, score_width) + 255) // 256) * 256)
        for start in range(0, rows, len(scratch)):
            part = slice(start, min(rows, start + len(scratch)))
            scores = scratch[:part.stop - start]
            scores[:, :width].fill_(-torch.inf)
            extra = (candidates[part], candidate_lengths[part]) if self.candidates else ()
            self.score(q[part], qs[part], weights[part], k, scale,
                       page_table[part], lengths[part], active, *extra, scores)
            live = lengths[part].clamp_min(0).minimum(active[:1]).clamp_max(self.width)
            if width < self.width:
                torch._assert_async((live <= width).all(), "index score width below live extent")
            ids, blocks, counts = select(scores[:, :width], live, self.topk,
                                         candidates=extra[0] if extra else None, publish=self.publish)
            out[part].copy_(ids)
            if self.publish:
                candidate_out[part].copy_(blocks)
                candidate_out_lengths[part].copy_(counts)
        return out, None
