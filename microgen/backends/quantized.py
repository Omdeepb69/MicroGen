"""Per-channel weight-only quantization backend (INT8 and FP8 storage).

Weights are stored in 8 bits with one floating-point scale per output channel and
dequantized to the activation dtype on every forward call before a regular dense
matmul. This reduces the resident weight memory of the quantized projections; it
does not use low-precision matmul kernels, so it adds dequantization work per call
and is not expected to be faster than the full-precision model.
"""

from dataclasses import dataclass
import logging
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from microgen.devices import Device
from microgen.backends.layers import DenseWeights, dense_weights, iter_dense_children
from microgen.backends.pytorch import PyTorchBackend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuantFormat:
    """Storage dtype and the largest finite magnitude it represents."""

    dtype: torch.dtype
    max_value: float
    rounds_to_integer: bool


QUANT_FORMATS: Dict[str, QuantFormat] = {
    "int8": QuantFormat(dtype=torch.int8, max_value=127.0, rounds_to_integer=True),
}
# float8 dtypes first shipped in torch 2.1; older installs simply do not offer "fp8".
if hasattr(torch, "float8_e4m3fn"):
    QUANT_FORMATS["fp8"] = QuantFormat(dtype=torch.float8_e4m3fn, max_value=448.0, rounds_to_integer=False)


def get_quant_format(quant_type: str) -> QuantFormat:
    """Resolve a quantization format name, failing loudly on unknown names."""
    try:
        return QUANT_FORMATS[quant_type.lower()]
    except KeyError:
        raise ValueError(f"Unsupported quant_type '{quant_type}'. Supported: {sorted(QUANT_FORMATS)}") from None


class QuantizedLinear(nn.Module):
    """Dense layer holding per-output-channel 8-bit weights and float scales."""

    def __init__(self, weight_int8: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        # Buffer keeps its historical name; it holds int8 or float8 codes depending on the format.
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("scales", scales)
        self.bias = nn.Parameter(bias.clone(), requires_grad=False) if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_fp = self.weight_int8.to(x.dtype) * self.scales.to(x.dtype)
        return nn.functional.linear(x, weight_fp, self.bias)


def quantize_weights_per_channel(weights: DenseWeights, quant_format: QuantFormat) -> QuantizedLinear:
    """Quantize (out_features, in_features) weights with one scale per output channel."""
    weight = weights.weight.float()
    max_vals = torch.max(torch.abs(weight), dim=-1, keepdim=True).values
    scales = torch.clamp(max_vals / quant_format.max_value, min=1e-8)
    scaled = weight / scales
    if quant_format.rounds_to_integer:
        scaled = torch.round(scaled)
    codes = scaled.clamp(-quant_format.max_value, quant_format.max_value).to(quant_format.dtype)
    return QuantizedLinear(
        weight_int8=codes.contiguous(),
        scales=scales.to(weights.weight.dtype),
        bias=weights.bias,
    )


def quantize_linear_layer_per_channel(module: nn.Module, quant_type: str = "int8") -> QuantizedLinear:
    """Quantize an `nn.Linear` or GPT-2 `Conv1D` layer per output channel."""
    weights = dense_weights(module)
    if weights is None:
        raise TypeError(f"Cannot quantize module of type {type(module).__name__}; expected nn.Linear or Conv1D.")
    return quantize_weights_per_channel(weights, get_quant_format(quant_type))


class QuantizedPyTorchBackend(PyTorchBackend):
    """Execution backend applying per-channel weight-only INT8/FP8 quantization."""

    def __init__(self, device: Optional[Device] = None, quant_type: str = "int8") -> None:
        super().__init__(device=device)
        self._quant_format = get_quant_format(quant_type)
        self.quant_type = quant_type.lower()
        self._quantized = False
        self.num_quantized_layers = 0

    def load_model(
        self,
        model_name_or_path: str,
        model_instance: Optional[PreTrainedModel] = None,
        trust_remote_code: bool = False,
    ) -> None:
        """Load causal LM model weights and apply per-channel quantization."""
        super().load_model(model_name_or_path, model_instance=model_instance, trust_remote_code=trust_remote_code)
        self.quantize_model()

    def quantize_model(self) -> None:
        """Replace every untied dense projection with a quantized layer.

        Tied weights (e.g. an lm_head sharing the token embedding) are left in full
        precision: quantizing them would add a copy while the original stays resident.
        """
        if self._model is None or self._quantized:
            return

        count = 0
        for parent, name, _, weights in list(iter_dense_children(self._model)):
            setattr(parent, name, quantize_weights_per_channel(weights, self._quant_format))
            count += 1

        if count == 0:
            raise RuntimeError(
                f"No quantizable dense layers found in {type(self._model).__name__}; refusing to report a "
                "quantized model that is unchanged."
            )
        self.num_quantized_layers = count
        self._quantized = True
        logger.info("quantized model", extra={"quant_type": self.quant_type, "layers": count})

    def get_memory_usage(self) -> Dict[str, Any]:
        """Return memory usage metrics including quantization state."""
        info = super().get_memory_usage()
        info["quant_type"] = self.quant_type
        info["is_quantized"] = self._quantized
        info["num_quantized_layers"] = self.num_quantized_layers
        return info
