# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocabulary heads stored in B12X's exact 12-bit packed BF16 form.

The checkpoint's BF16 head loads unchanged; after loading it is packed, in
its own storage, into one sign-and-mantissa byte plus a 4-bit exponent code
per value, with the rare out-of-window values kept exactly in a per-row
exception list. Packing
verifies that every bit round-trips and refuses otherwise, so the served head
is the checkpoint tensor in 75% of the bytes, not an approximation.

The packed head runs only through the logits processor's vocabulary
projection, which reads the packed bytes directly: B12X's prepared projection,
or TileLang's with the TileLang linear backend.
"""

import importlib.util
import os

import torch
from torch.nn import Parameter

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from spark_ds41.direct_io.weight_transfer import rebind_parameter as replace_parameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
def get_b12x_packed_bf16_vocab_projection():
    return None

logger = init_logger(__name__)


def _tilelang_packed_bf16_supported() -> bool:
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and importlib.util.find_spec("tilelang") is not None
    )


def packed_bf16_supported(input_size: int, params_dtype: torch.dtype) -> bool:
    if params_dtype != torch.bfloat16 or input_size <= 0 or input_size % 128 != 0:
        return False
    kernel_config = get_current_vllm_config().kernel_config
    if kernel_config.linear_backend == "tilelang":
        return _tilelang_packed_bf16_supported()
    projection = get_b12x_packed_bf16_vocab_projection()
    return projection is not None and projection.is_supported()


class PackedBf16LmHeadMethod(QuantizeMethodBase):
    """A BF16 LM head served from its exact 12-bit packed form."""

    def __init__(self) -> None:
        super().__init__()
        kernel_config = get_current_vllm_config().kernel_config
        self.tilelang = kernel_config.linear_backend == "tilelang"

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from spark_ds41.worker import display_carveout

        n = sum(output_partition_sizes)
        k = input_size_per_partition
        shape = (n, k)
        # In the GB10 display carve-out when it is required: the checkpoint
        # streams straight in and the head is then packed where it lies with
        # GPU_CACHEABLE_YES so repeat refinement passes keep L2 reuse. The
        # single-pass 8-bit screening table W_q is allocated separately as
        # GPU_CACHEABLE_NO once compaction reclaims the packed slack.
        data = display_carveout.allocate(
            shape,
            params_dtype,
            torch.get_default_device(),
            cacheable=True,
        )
        weight = Parameter(
            data if data is not None else torch.empty(*shape, dtype=params_dtype),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        weight = layer.weight.data
        in_features = int(weight.shape[1])
        # In place: the packed rows take the first three quarters of the BF16
        # head's own storage, so loading frees nothing the BF16 head would not.
        # On GB10 freed memory stays charged to the process, so an extra
        # allocation and free here would cost host memory for good.
        if self.tilelang:
            from spark_ds41.tilelang.vocab import pack_bf16_weight

            packed = pack_bf16_weight(weight, in_place=True)
        else:
            projection = get_b12x_packed_bf16_vocab_projection()
            if projection is not None:
                packed = projection.pack(weight, in_place=True)
            else:
                from spark_ds41.tilelang.vocab import pack_bf16_weight

                packed = pack_bf16_weight(weight, in_place=True)
        from spark_ds41.worker import display_carveout

        del weight
        values = packed.values
        if getattr(layer, "_carveout_screen_wq", None) is None:
            values = display_carveout.compact(values)
        replace_parameter(layer, "weight", values)
        replace_parameter(layer, "weight_exception_rows", packed.exception_rows)
        replace_parameter(layer, "weight_exception_entries", packed.exception_entries)
        replace_parameter(layer, "weight_row_offsets", packed.row_offsets)
        layer.packed_bf16_in_features = in_features
        layer.packed_bf16_exponent_base = packed.exponent_base
        layer.packed_bf16_exceptions = packed.exceptions
        layer._already_called_process_weights_after_loading = True
        if self.tilelang:
            from spark_ds41.tilelang.vocab import _ensure_screen_weights

            if (
                getattr(layer, "_carveout_screen_wq", None) is None
                and os.getenv("VLLM_DS41_CARVEOUT_SCREEN_WQ", "1") != "0"
            ):
                wq = display_carveout.allocate(
                    (int(values.shape[0]), in_features),
                    torch.uint8,
                    values.device,
                    optional=True,
                    cacheable=False,
                )
                if wq is not None:
                    layer._carveout_screen_wq = wq
            _ensure_screen_weights(layer)
            # The model's head dtype: FP32 logits as DeepSeek's reference head, or
            # the model dtype. The projection is declared with it when the worker
            # prepares kernels (declare_layer_kernels).
            model_config = get_current_vllm_config().model_config
            layer.tilelang_vocab_dtype = (
                model_config.head_dtype if model_config else torch.bfloat16
            )
        logger.info_once(
            "Packed the BF16 LM head exactly into 12 bits per weight: "
            "exponents %d..%d, %d out-of-window values kept exactly per shard.",
            packed.exponent_base,
            packed.exponent_base + 14,
            packed.exceptions,
        )

    def declare_layer_kernels(self, layer: torch.nn.Module) -> None:
        """With the TileLang backend, declare the packed head's projection: once the
        head is packed, since its kernels depend on the exponent base packing found."""
        if not self.tilelang or not hasattr(layer, "packed_bf16_exponent_base"):
            return
        from spark_ds41.tilelang.vocab import prepare_packed_head

        prepare_packed_head(layer, layer.tilelang_vocab_dtype)

    @staticmethod
    def packed_weight(layer: torch.nn.Module):
        """The layer's current packed tensors (after any relocation)."""
        tilelang_method = getattr(getattr(layer, "quant_method", None), "tilelang", False)
        if not tilelang_method:
            projection = get_b12x_packed_bf16_vocab_projection()
            if projection is not None:
                return projection.PackedBf16Weight(
                    layer.weight,
                    layer.packed_bf16_exponent_base,
                    layer.weight_exception_rows,
                    layer.weight_exception_entries,
                    layer.weight_row_offsets,
                    layer.packed_bf16_exceptions,
                )
        from spark_ds41.tilelang.vocab import PackedBf16Weight

        return PackedBf16Weight(
            layer.weight,
            layer.packed_bf16_exponent_base,
            layer.weight_exception_rows,
            layer.weight_exception_entries,
            layer.weight_row_offsets,
            layer.packed_bf16_exceptions,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise RuntimeError(
            "A packed BF16 LM head runs only through the logits processor's "
            "vocabulary projection (linear backend b12x or tilelang, no bias)."
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("A packed BF16 LM head is not an input embedding.")
