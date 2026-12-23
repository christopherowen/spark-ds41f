# SPDX-License-Identifier: Apache-2.0
"""Stop verifying a doomed draft half way through the model.

A one-stream decode step verifies one row more than the drafts it keeps, and the
step's cutoff picks them from the drafter's confidences before the forward. Once the
target has run some layers over those rows, its own state says more about whether it
will agree with a draft. ``MidCut`` reads the state that enters one layer (the *tap*),
scores each kept draft with a small linear probe, and marks the rows past the first
draft that no longer pays as padding: the routed experts of every later layer skip
them, as they skip the rows the step's own cutoff drops.

The output does not change. The rows dropped are always the last ones, no kept row
reads them, and a request commits no token past its last kept row. Whether a token is
emitted must not depend on the target's own state, though, so a cut that reads that
state is used only where verification compares each draft with the token the target
emits anyway: greedy steps and coupled Gumbel-max steps (``eligible``). Every other
step, and every step of more than one request, runs as without it.

The state is replicated, so every tensor-parallel rank computes the same cut and no
message is added. Nothing here touches the drafter: the probe is a separate file,
fitted offline from recorded steps (``Recorder``) by
``experiments/2026-12-23-single-stream-unlocks/mid_cut_probe.py``.

A decode forward replays a CUDA graph, so what the graph reads and writes lives in
buffers that never move: ``arm`` stages the step's drafts there before the forward and
``disarm`` stages a cutoff that nothing falls below.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch

from spark_ds41.cluster_features import MidCutConfig, get_mid_cut_config

logger = logging.getLogger(__name__)

# The most drafts a one-stream step verifies, and its rows: the last token's first.
MAX_DRAFTS = 7
MAX_ROWS = 1 + MAX_DRAFTS
PROBE_FORMAT = "mid-cut-1"
# A log cutoff nothing falls below (finite: it is a kernel argument).
OFF = -1e38
# Steps a recorder keeps on the device between two files (about 300 KB a step).
FLUSH_STEPS = 256


def eligible(
    *,
    num_reqs: int,
    has_prefill: bool,
    num_tokens: int,
    num_drafts: int,
    has_cut: bool,
    emits_target_token: bool,
    lite: bool,
) -> bool:
    """Whether a step may be cut inside the forward: one request's decode rows alone
    (its last token, then its drafts), already under the step's own cutoff, and
    verified by a rule whose emitted token does not depend on the drafts."""
    return (
        num_reqs == 1
        and not has_prefill
        and 0 < num_drafts <= MAX_DRAFTS
        and num_tokens == num_drafts + 1
        and has_cut
        and emits_target_token
        and not lite
    )


def check_tap(layer: int, *, start: int, end: int, blocked: dict[int, str]) -> None:
    """The state entering ``layer`` is written by that layer's first kernel, which can
    do so only where nothing else happens to the state on its way in."""
    if not start < layer < end:
        raise ValueError(f"mid_cut: layer {layer} is not inside layers {start}..{end - 1}")
    if layer in blocked:
        raise ValueError(f"mid_cut: layer {layer} cannot be tapped: {blocked[layer]}")


def read_probe(path: str, sha256: str | None) -> dict[str, Any]:
    """The probe's tensors and metadata, checked against its recorded digest."""
    from safetensors import safe_open

    if sha256 is not None:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"mid_cut: {path} has sha256 {digest}, expected {sha256}")
    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata() or {})
        tensors = {name: handle.get_tensor(name) for name in handle.keys()}
    if meta.get("format") != PROBE_FORMAT:
        raise ValueError(f"mid_cut: {path} is not a {PROBE_FORMAT} file")
    return {"meta": meta, "tensors": tensors}


def check_probe(probe: dict[str, Any], *, hidden: int, vocab: int, checkpoint: str) -> int:
    """The probe's tap layer, once its shapes and its checkpoint match the model's."""
    tensors, meta = probe["tensors"], probe["meta"]
    cols = int(tensors["projection"].shape[0])
    expected = {
        "projection": (cols, hidden),
        "offset": (cols,),
        "table": (vocab, cols),
        "gain": (1,),
        "bias": (MAX_DRAFTS,),
    }
    for name, shape in expected.items():
        if tuple(tensors[name].shape) != shape:
            raise ValueError(
                f"mid_cut: probe {name} has shape {tuple(tensors[name].shape)}, expected {shape}"
            )
        if not bool(torch.isfinite(tensors[name].float()).all()):
            raise ValueError(f"mid_cut: probe {name} has values that are not finite")
    if meta.get("checkpoint") != checkpoint:
        raise ValueError(
            f"mid_cut: the probe was fitted on {meta.get('checkpoint')!r}, not {checkpoint!r}"
        )
    return int(meta["layer"])


def _from_rank_zero(load: Any) -> Any:
    """``load()`` on the first tensor-parallel rank, its result (or its error) on all:
    one file on one node, and every rank scoring with the same bits."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    box: list[Any] = [None, None]
    if group.rank_in_group == 0:
        try:
            box[0] = load()
        except Exception as error:  # noqa: BLE001
            box[1] = f"{type(error).__name__}: {error}"
    if group.world_size > 1:
        torch.distributed.broadcast_object_list(
            box, src=group.ranks[0], group=group.cpu_group
        )
    if box[1] is not None:
        raise ValueError(box[1])
    return box[0]


class Recorder:
    """Writes one-stream steps for the offline fit: each tapped state, the state the
    LM head read, the tokens, the drafter's confidences, and what was verified."""

    def __init__(self, directory: str, layers: tuple[int, ...], steps: int, checkpoint: str):
        self.directory = Path(directory) / time.strftime("%Y%m%dT%H%M%S")
        self.layers = layers
        self.left = steps
        self.checkpoint = checkpoint
        self._steps: list[dict[str, torch.Tensor]] = []
        self._files = 0
        self._requests: dict[str, int] = {}
        self.directory.mkdir(parents=True)

    def add(
        self,
        req_id: str,
        states: list[torch.Tensor],
        final: torch.Tensor,
        input_ids: torch.Tensor,
        confidence: torch.Tensor,
        cut: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> None:
        if self.left <= 0:
            return
        rows, drafts = final.shape[0], confidence.shape[0]
        request = self._requests.setdefault(req_id, len(self._requests))
        self._steps.append(
            {
                "states": torch.stack([state[:rows] for state in states]),
                "final": final.clone(),
                "ids": input_ids[:rows].clone(),
                "confidence": torch.nn.functional.pad(confidence, (0, MAX_DRAFTS - drafts)),
                "cut": cut[:1].clone(),
                "sampled": num_sampled[:1].clone(),
                "shape": torch.tensor([[request, rows]], dtype=torch.int32),
            }
        )
        self.left -= 1
        if len(self._steps) >= FLUSH_STEPS or self.left == 0:
            self.flush()

    def flush(self) -> None:
        from safetensors.torch import save_file
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        steps, self._steps = self._steps, []
        if not steps:
            return
        with gpu_sync_allowed():
            tensors = {
                "states": torch.cat([s["states"] for s in steps], dim=1),
                "final": torch.cat([s["final"] for s in steps]),
                "ids": torch.cat([s["ids"] for s in steps]),
                "confidence": torch.stack([s["confidence"] for s in steps]),
                "cut": torch.cat([s["cut"] for s in steps]),
                "sampled": torch.cat([s["sampled"] for s in steps]),
                "shape": torch.cat([s["shape"] for s in steps]),
            }
            tensors = {name: tensor.cpu().contiguous() for name, tensor in tensors.items()}
        target = self.directory / f"steps-{self._files:05d}.safetensors"
        partial = target.with_suffix(".partial")
        save_file(
            tensors,
            str(partial),
            metadata={
                "layers": ",".join(map(str, self.layers)),
                "checkpoint": self.checkpoint,
            },
        )
        partial.rename(target)
        self._files += 1
        logger.info("mid_cut: wrote %s, %d steps left", target, self.left)


class MidCut:
    """The buffers, probe and switches of the cut (or of a recording) on one rank."""

    def __init__(
        self,
        config: MidCutConfig,
        *,
        hidden: int,
        vocab: int,
        checkpoint: str,
        start: int,
        end: int,
        blocked: dict[int, str],
        first_rank: bool,
    ) -> None:
        self.log_tau = math.log(config.tau)
        self.recorder: Recorder | None = None
        self.probe: dict[str, torch.Tensor] | None = None
        if config.probe is not None:
            path, digest = config.probe, config.sha256
            loaded = _from_rank_zero(lambda: read_probe(path, digest))
            self.layers = (
                check_probe(loaded, hidden=hidden, vocab=vocab, checkpoint=checkpoint),
            )
            tensors = loaded["tensors"]
            self.gain = float(tensors["gain"][0])
            place = torch.empty(0).device
            self.probe = {
                "projection": tensors["projection"].to(place, torch.bfloat16),
                "offset": tensors["offset"].to(place, torch.float32),
                "table": tensors["table"].to(place, torch.bfloat16),
                "bias": tensors["bias"].to(place, torch.float32),
            }
        else:
            self.layers = config.layers
        for layer in self.layers:
            check_tap(layer, start=start, end=end, blocked=blocked)
        self.states = {
            layer: torch.zeros((MAX_ROWS, hidden), dtype=torch.bfloat16)
            for layer in self.layers
        }
        # [log cutoff, one confidence term a draft]; the drafts still kept; and each
        # draft's log probability. Kernels in the graph hold these addresses.
        self.stage = torch.zeros((1 + MAX_DRAFTS,), dtype=torch.float32)
        self.stage[0] = OFF
        self.live = torch.zeros((1,), dtype=torch.int32)
        self.log_accept = torch.zeros((MAX_DRAFTS,), dtype=torch.float32)
        self._armed = False
        self._recording: tuple[str, int, int, torch.Tensor] | None = None
        if config.capture is not None and first_rank:
            self.recorder = Recorder(config.capture, self.layers, config.steps, checkpoint)
        if self.probe is not None:
            from spark_ds41.tilelang import mid_cut as kernels

            kernels.declare(hidden, int(self.probe["projection"].shape[0]), MAX_DRAFTS)
        logger.info(
            "mid_cut: %s, layers %s",
            f"cutting below {config.tau}" if self.probe is not None else "recording",
            self.layers,
        )

    # -- inside the forward -------------------------------------------------------

    def tap(self, layer: int, rows: int) -> torch.Tensor | None:
        """Where the state entering ``layer`` goes in a step of ``rows`` rows."""
        state = self.states.get(layer)
        return state[:rows] if state is not None and 2 <= rows <= MAX_ROWS else None

    def launch(self, state: torch.Tensor, input_ids: torch.Tensor) -> None:
        """Score the step's drafts from ``state`` and drop the rows that do not pay."""
        if self.probe is None:
            return
        from vllm.forward_context import get_forward_context

        from spark_ds41.tilelang import mid_cut as kernels

        is_padding = get_forward_context().is_padding
        if is_padding is None:
            return
        rows = state.shape[0]
        kernels.score(
            state,
            input_ids[:rows],
            self.probe["projection"],
            self.probe["offset"],
            self.probe["table"],
            self.stage,
            self.live,
            self.log_accept,
        )
        kernels.apply(is_padding[:rows], self.stage, self.live, self.log_accept)

    # -- around it ------------------------------------------------------------------

    def arm(
        self, req_id: str, confidence: torch.Tensor, slot: int, cut: torch.Tensor, drafts: int
    ) -> torch.Tensor:
        """Stage an eligible step. Returns the cut its verification must read, which
        the forward may lower; ``cut`` itself keeps the step's first one."""
        if self.probe is None:
            self._recording = (req_id, slot, drafts, cut)
            return cut
        from spark_ds41.tilelang import mid_cut as kernels

        kernels.stage(
            confidence[slot], cut[:1], self.probe["bias"], self.stage, self.live,
            drafts, self.gain, self.log_tau,
        )  # fmt: skip
        self._armed = True
        return self.live

    def disarm(self) -> None:
        """A replayed graph of this step's size must not cut it."""
        self._recording = None
        if self._armed:
            from spark_ds41.tilelang import mid_cut as kernels

            assert self.probe is not None
            kernels.stage(
                self.stage[1:], self.live, self.probe["bias"], self.stage, self.live,
                0, 0.0, OFF,
            )  # fmt: skip
            self._armed = False

    def record(
        self,
        final: torch.Tensor,
        input_ids: torch.Tensor,
        confidence: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> None:
        """Keep a verified step for the offline fit (the first rank, when recording)."""
        recording, self._recording = self._recording, None
        if recording is None or self.recorder is None:
            return
        req_id, slot, drafts, cut = recording
        self.recorder.add(
            req_id,
            [self.states[layer] for layer in self.layers],
            final[: drafts + 1],
            input_ids,
            confidence[slot, :drafts],
            cut,
            num_sampled,
        )


def of(runner: Any) -> MidCut | None:
    """The cut a runner's model was built with, if any."""
    find = getattr(runner, "_language_model", None)
    model = getattr(find(), "model", None) if callable(find) else None
    cut = getattr(model, "mid_cut", None)
    return cut if isinstance(cut, MidCut) else None


def build(
    vllm_config: Any, *, start: int, end: int, blocked: dict[int, str]
) -> MidCut | None:
    """The configured cut, or None. Called while the model is built, so its buffers are
    on the model's device before any graph is captured."""
    config = get_mid_cut_config(vllm_config)
    if config is None:
        return None
    from vllm.distributed import get_tensor_model_parallel_rank

    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        raise ValueError("mid_cut needs every layer on every rank (no pipeline stages)")
    model = vllm_config.model_config
    return MidCut(
        config,
        hidden=model.hf_config.hidden_size,
        vocab=model.hf_config.vocab_size,
        checkpoint=Path(str(model.model)).name,
        start=start,
        end=end,
        blocked=blocked,
        first_rank=get_tensor_model_parallel_rank() == 0,
    )
