"""Uniform access to dense projection layers across HuggingFace model families.

GPT-2 style models implement projections with `transformers.pytorch_utils.Conv1D`
(weight stored as (in_features, out_features)) rather than `nn.Linear` (weight
stored as (out_features, in_features)). Weight-rewriting backends (quantization,
tensor parallelism) go through this module so both layouts take the same path.
"""

from dataclasses import dataclass
from typing import Iterator, Optional, Set, Tuple

import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D


@dataclass(frozen=True)
class DenseWeights:
    """A projection's parameters in `nn.Linear` layout: weight is (out_features, in_features)."""

    weight: torch.Tensor
    bias: Optional[torch.Tensor]


def dense_weights(module: nn.Module) -> Optional[DenseWeights]:
    """Return the module's weights in `nn.Linear` layout, or None if it is not a dense projection."""
    if isinstance(module, nn.Linear):
        bias = module.bias.data if module.bias is not None else None
        return DenseWeights(weight=module.weight.data, bias=bias)
    if isinstance(module, Conv1D):
        return DenseWeights(weight=module.weight.data.t(), bias=module.bias.data)
    return None


def tied_storages(model: nn.Module) -> Set[int]:
    """Return storage pointers shared by more than one parameter (e.g. tied embeddings/lm_head).

    Rewriting a tied weight would leave the original tensor alive through its other owner,
    so callers skip these to avoid increasing memory and silently untying the model.
    """
    counts: dict = {}
    for _, param in model.named_parameters(remove_duplicate=False):
        ptr = param.untyped_storage().data_ptr()
        counts[ptr] = counts.get(ptr, 0) + 1
    return {ptr for ptr, count in counts.items() if count > 1}


def iter_dense_children(model: nn.Module) -> Iterator[Tuple[nn.Module, str, nn.Module, DenseWeights]]:
    """Yield (parent, child_name, child, weights) for every untied dense projection in `model`."""
    tied = tied_storages(model)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            weights = dense_weights(child)
            if weights is None:
                continue
            if child.weight.untyped_storage().data_ptr() in tied:
                continue
            yield parent, name, child, weights
