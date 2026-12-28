"""In-process tensor-parallel PyTorch backend.

Projection weights are split Megatron-style (column-parallel for QKV / up projections,
row-parallel for output / down projections) and each shard is placed on its rank's
device. All shards are driven from a single Python process: shard outputs are moved
back to the primary device and concatenated (column) or summed (row), which stands in
for the all-gather / all-reduce of a real multi-process implementation.

This is a correctness model of tensor-parallel sharding, useful for studying memory
distribution and numerical equivalence. It is not a performance implementation: there
is no torch.distributed process group or NCCL collective, and it should not be expected
to be faster than running the unsharded model on one device.
"""

import logging
from typing import Dict, Any, FrozenSet, Optional, List, Sequence

import torch
import torch.nn as nn
from transformers import PreTrainedModel

from microgen.devices import Device, get_device
from microgen.backends.layers import iter_dense_children
from microgen.backends.pytorch import PyTorchBackend

logger = logging.getLogger(__name__)

COLUMN_PARALLEL_NAMES: FrozenSet[str] = frozenset(
    {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "fc1", "c_attn", "c_fc"}
)
ROW_PARALLEL_NAMES: FrozenSet[str] = frozenset({"o_proj", "down_proj", "fc2", "c_proj"})


def _shard_bounds(total: int, world_size: int) -> List[slice]:
    shard = total // world_size
    return [slice(r * shard, (r + 1) * shard if r < world_size - 1 else total) for r in range(world_size)]


def _resolve_devices(devices: Optional[Sequence[torch.device]], world_size: int, default: torch.device) -> List[torch.device]:
    if devices is None:
        return [default] * world_size
    if len(devices) != world_size:
        raise ValueError(f"Expected {world_size} shard devices, got {len(devices)}.")
    return list(devices)


class ColumnParallelLinear(nn.Module):
    """Linear layer sharded along output features (dim 0); outputs are gathered by concatenation."""

    def __init__(
        self,
        full_weight: torch.Tensor,
        full_bias: Optional[torch.Tensor],
        world_size: int,
        devices: Optional[Sequence[torch.device]] = None,
    ) -> None:
        super().__init__()
        self.world_size = world_size
        out_features, in_features = full_weight.shape
        if out_features < world_size:
            raise ValueError(f"Cannot split {out_features} output features across {world_size} ranks.")
        shard_devices = _resolve_devices(devices, world_size, full_weight.device)

        self.shards = nn.ModuleList()
        for bounds, device in zip(_shard_bounds(out_features, world_size), shard_devices):
            linear = nn.Linear(
                in_features,
                bounds.stop - bounds.start,
                bias=full_bias is not None,
                device=device,
                dtype=full_weight.dtype,
            )
            linear.weight.data.copy_(full_weight[bounds, :])
            if full_bias is not None:
                linear.bias.data.copy_(full_bias[bounds])
            linear.requires_grad_(False)
            self.shards.append(linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = [shard(x.to(shard.weight.device)).to(x.device) for shard in self.shards]
        return torch.cat(outputs, dim=-1)


class RowParallelLinear(nn.Module):
    """Linear layer sharded along input features (dim 1); partial outputs are summed (all-reduce)."""

    def __init__(
        self,
        full_weight: torch.Tensor,
        full_bias: Optional[torch.Tensor],
        world_size: int,
        devices: Optional[Sequence[torch.device]] = None,
    ) -> None:
        super().__init__()
        self.world_size = world_size
        out_features, in_features = full_weight.shape
        if in_features < world_size:
            raise ValueError(f"Cannot split {in_features} input features across {world_size} ranks.")
        shard_devices = _resolve_devices(devices, world_size, full_weight.device)
        self._bounds = _shard_bounds(in_features, world_size)

        self.shards = nn.ModuleList()
        for bounds, device in zip(self._bounds, shard_devices):
            linear = nn.Linear(
                bounds.stop - bounds.start, out_features, bias=False, device=device, dtype=full_weight.dtype
            )
            linear.weight.data.copy_(full_weight[:, bounds])
            linear.requires_grad_(False)
            self.shards.append(linear)

        # Bias is applied once, after the reduction.
        self.bias = nn.Parameter(full_bias.clone(), requires_grad=False) if full_bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: Optional[torch.Tensor] = None
        for bounds, shard in zip(self._bounds, self.shards):
            partial = shard(x[..., bounds].to(shard.weight.device)).to(x.device)
            output = partial if output is None else output + partial
        assert output is not None
        if self.bias is not None:
            output = output + self.bias
        return output


class TensorParallelPyTorchBackend(PyTorchBackend):
    """In-process tensor-parallel backend; see module docstring for what it does and does not model."""

    def __init__(
        self,
        world_size: int = 2,
        devices: Optional[List[Device]] = None,
    ) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if devices is not None and len(devices) != world_size:
            raise ValueError(f"Expected {world_size} devices, got {len(devices)}.")
        primary_device = devices[0] if devices else get_device("cpu")
        super().__init__(device=primary_device)
        self.world_size = world_size
        self.devices = list(devices) if devices is not None else [primary_device] * world_size
        self._is_parallel = False
        self.num_sharded_layers = 0

    def load_model(
        self,
        model_name_or_path: str,
        model_instance: Optional[PreTrainedModel] = None,
        trust_remote_code: bool = False,
    ) -> None:
        """Load model and partition projection weights into tensor-parallel shards."""
        super().load_model(model_name_or_path, model_instance=model_instance, trust_remote_code=trust_remote_code)
        if self.world_size > 1:
            self.apply_tensor_parallelism()

    def apply_tensor_parallelism(self) -> None:
        """Replace attention/MLP projections with column- or row-parallel shards on the rank devices."""
        if self._model is None or self._is_parallel:
            return

        shard_devices = [d.torch_device for d in self.devices]
        count = 0
        for parent, name, _, weights in list(iter_dense_children(self._model)):
            if name in COLUMN_PARALLEL_NAMES:
                layer: nn.Module = ColumnParallelLinear(weights.weight, weights.bias, self.world_size, shard_devices)
            elif name in ROW_PARALLEL_NAMES:
                layer = RowParallelLinear(weights.weight, weights.bias, self.world_size, shard_devices)
            else:
                continue
            setattr(parent, name, layer)
            count += 1

        if count == 0:
            raise RuntimeError(
                f"No tensor-parallel projection layers recognised in {type(self._model).__name__}; "
                f"expected names in {sorted(COLUMN_PARALLEL_NAMES | ROW_PARALLEL_NAMES)}."
            )
        self.num_sharded_layers = count
        self._is_parallel = True
        logger.info("applied tensor parallelism", extra={"world_size": self.world_size, "layers": count})

    def get_memory_usage(self) -> Dict[str, Any]:
        """Return aggregate memory metrics across tensor-parallel ranks."""
        info = super().get_memory_usage()
        info["world_size"] = self.world_size
        info["is_tensor_parallel"] = self._is_parallel
        info["num_sharded_layers"] = self.num_sharded_layers
        info["ranks"] = [d.name for d in self.devices]
        return info
