"""Paged attention for batched decode: attention reads K/V directly from the block pool.

Without this module, every layer of every decode step gathers each sequence's blocks
into a contiguous tensor and pads the batch to a common length before attention
(`BatchedCacheView`). With it, a decode step:

1. scatters each row's one new key/value into its own slot of the pool
   (`PagedDecodeBatch.update`, a single indexed write per layer), and
2. computes attention with a kernel that walks each row's block table
   (`PAGED_ATTENTION_KERNELS`), so nothing is gathered, copied or padded.

The kernel is wired into HuggingFace models through `AttentionInterface` under the
name `ATTENTION_IMPLEMENTATION` (registered by `register_attention_implementation()`,
which `PyTorchBackend.enable_paged_attention()` calls). When no paged metadata is passed (prefill, contiguous
caches, speculative verification), the registered function delegates to the stock
SDPA implementation with SDPA's mask, so switching a model to it changes nothing else.

Scope: decode only (one query token per row). Prefill keeps the gather path.
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AttentionInterface
from transformers.cache_utils import Cache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

from microgen.runtime.paged_kv import PagedKVCache, PagedKVPool

logger = logging.getLogger(__name__)

ATTENTION_IMPLEMENTATION = "microgen_paged"

# (query (B, Hq, D), key_pool, value_pool (N, block_size, Hkv, D), block_tables (B, max_blocks),
#  context_lens (B,), scale) -> (B, Hq, D)
PagedAttentionKernel = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor
]


def torch_paged_decode_attention(
    query: torch.Tensor,
    key_pool: torch.Tensor,
    value_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Reference implementation in plain PyTorch.

    It gathers the batch's blocks with one indexing op per layer, so it is not
    copy-free; it is the correctness oracle for the Triton kernel and the
    implementation used where Triton cannot run.
    """
    batch, num_q_heads, head_dim = query.shape
    _, block_size, num_kv_heads, _ = key_pool.shape
    max_len = block_tables.shape[1] * block_size
    keys = key_pool[block_tables].reshape(batch, max_len, num_kv_heads, head_dim)
    values = value_pool[block_tables].reshape(batch, max_len, num_kv_heads, head_dim)
    groups = num_q_heads // num_kv_heads
    keys = keys.repeat_interleave(groups, dim=2).float()
    values = values.repeat_interleave(groups, dim=2).float()

    scores = torch.einsum("bhd,bthd->bht", query.float(), keys) * scale
    positions = torch.arange(max_len, device=query.device)
    scores = scores.masked_fill(positions[None, None, :] >= context_lens[:, None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bht,bthd->bhd", probs, values).to(query.dtype)


def _triton_kernel() -> Optional[Callable[..., Any]]:
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None

    # The block-table width changes as sequences grow; without this, Triton specializes on
    # its value (==1, divisible by 16) and recompiles mid-run.
    @triton.jit(do_not_specialize=["stride_bt"])
    def _paged_decode_kernel(
        q_ptr, k_ptr, v_ptr, out_ptr, block_tables_ptr, context_lens_ptr,
        scale,
        stride_qb, stride_qh,
        stride_kn, stride_kt, stride_kh,
        stride_bt,
        stride_ob, stride_oh,
        GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_P2: tl.constexpr,
        HEAD_DIM: tl.constexpr, HEAD_DIM_P2: tl.constexpr,
    ):
        row = tl.program_id(0)
        q_head = tl.program_id(1)
        kv_head = q_head // GROUPS

        dims = tl.arange(0, HEAD_DIM_P2)
        dim_mask = dims < HEAD_DIM
        slots = tl.arange(0, BLOCK_SIZE_P2)

        q = tl.load(q_ptr + row * stride_qb + q_head * stride_qh + dims, mask=dim_mask, other=0.0).to(tl.float32)
        context_len = tl.load(context_lens_ptr + row)

        # Loop-carried values start as fp32 tensors: the compiler requires a stable type.
        running_max = tl.max(tl.full([BLOCK_SIZE_P2], float("-inf"), tl.float32), axis=0)
        running_sum = tl.sum(tl.zeros([BLOCK_SIZE_P2], tl.float32), axis=0)
        acc = tl.zeros([HEAD_DIM_P2], dtype=tl.float32)
        for logical_block in range(0, tl.cdiv(context_len, BLOCK_SIZE)):
            block_id = tl.load(block_tables_ptr + row * stride_bt + logical_block).to(tl.int64)
            positions = logical_block * BLOCK_SIZE + slots
            slot_mask = (slots < BLOCK_SIZE) & (positions < context_len)
            offsets = (
                block_id * stride_kn + slots[:, None] * stride_kt + kv_head * stride_kh + dims[None, :]
            )
            tile_mask = slot_mask[:, None] & dim_mask[None, :]
            k = tl.load(k_ptr + offsets, mask=tile_mask, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + offsets, mask=tile_mask, other=0.0).to(tl.float32)

            scores = tl.sum(k * q[None, :], axis=1) * scale
            scores = tl.where(slot_mask, scores, -float("inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=0))
            correction = tl.exp(running_max - new_max)
            weights = tl.exp(scores - new_max)
            running_sum = running_sum * correction + tl.sum(weights, axis=0)
            acc = acc * correction + tl.sum(weights[:, None] * v, axis=0)
            running_max = new_max

        out = acc / running_sum
        tl.store(out_ptr + row * stride_ob + q_head * stride_oh + dims, out, mask=dim_mask)

    def launch(
        query: torch.Tensor,
        key_pool: torch.Tensor,
        value_pool: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        batch, num_q_heads, head_dim = query.shape
        _, block_size, num_kv_heads, _ = key_pool.shape
        query = query.contiguous()
        out = torch.empty_like(query)
        _paged_decode_kernel[(batch, num_q_heads)](
            query, key_pool, value_pool, out, block_tables, context_lens,
            scale,
            query.stride(0), query.stride(1),
            key_pool.stride(0), key_pool.stride(1), key_pool.stride(2),
            block_tables.stride(0),
            out.stride(0), out.stride(1),
            GROUPS=num_q_heads // num_kv_heads,
            BLOCK_SIZE=block_size, BLOCK_SIZE_P2=triton.next_power_of_2(block_size),
            HEAD_DIM=head_dim, HEAD_DIM_P2=triton.next_power_of_2(head_dim),
        )
        return out

    return launch


# Kernel registry. Triton is imported (and its kernel defined) on first use, not on
# `import microgen`, so environments without a GPU or Triton pay nothing.
PAGED_ATTENTION_KERNELS: Dict[str, PagedAttentionKernel] = {"torch": torch_paged_decode_attention}
_triton_probed = False


def available_paged_attention_kernels() -> Dict[str, PagedAttentionKernel]:
    """Return the kernel registry, adding the Triton kernel if `triton` is importable."""
    global _triton_probed
    if not _triton_probed:
        _triton_probed = True
        triton_kernel = _triton_kernel()
        if triton_kernel is not None:
            PAGED_ATTENTION_KERNELS.setdefault("triton", triton_kernel)
    return PAGED_ATTENTION_KERNELS


def select_paged_attention_kernel(name: str, device: torch.device) -> Tuple[str, PagedAttentionKernel]:
    """Resolve a kernel name ("triton", "torch" or "auto") to (name, kernel).

    "auto" picks Triton on CUDA devices and the PyTorch reference elsewhere, and logs
    the choice. An explicitly requested kernel that is not available raises.
    """
    kernels = available_paged_attention_kernels()
    if name == "auto":
        name = "triton" if device.type == "cuda" and "triton" in kernels else "torch"
        logger.info("paged attention kernel selected", extra={"kernel": name, "device": str(device)})
    if name not in kernels:
        raise ValueError(
            f"Paged attention kernel {name!r} is not available; choose from {sorted(kernels)}"
            " (Triton requires the `triton` package)."
        )
    return name, kernels[name]


@dataclass
class PagedAttentionMetadata:
    """Per-step inputs the paged kernel needs, shared by every layer of one forward pass."""

    pool: PagedKVPool
    block_tables: torch.Tensor  # (batch, max_blocks) int32, padded with block 0
    context_lens: torch.Tensor  # (batch,) int32: tokens per row including the new one
    kernel: PagedAttentionKernel


def paged_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    paged_attention: Optional[PagedAttentionMetadata] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """HuggingFace attention function: paged decode when metadata is given, otherwise SDPA."""
    if paged_attention is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )
    if query.shape[2] != 1:
        raise ValueError(f"Paged attention handles decode only (one query token per row), got {query.shape[2]}.")
    key_pool, value_pool = paged_attention.pool.layer(module.layer_idx)  # type: ignore[arg-type]
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    out = paged_attention.kernel(
        query[:, :, 0, :], key_pool, value_pool, paged_attention.block_tables, paged_attention.context_lens, scale
    )
    return out.unsqueeze(1), None  # (batch, 1, heads, head_dim), the layout SDPA returns


def register_attention_implementation() -> str:
    """Register `ATTENTION_IMPLEMENTATION` with HuggingFace (idempotent) and return its name.

    The mask function is SDPA's, so non-paged calls get exactly the mask SDPA would.
    """
    AttentionInterface.register(ATTENTION_IMPLEMENTATION, paged_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(ATTENTION_IMPLEMENTATION, sdpa_mask)
    return ATTENTION_IMPLEMENTATION


class PagedDecodeBatch(Cache):
    """HuggingFace `Cache` for one decode step over paged sequences that share a pool.

    `update` writes each row's new key/value into its slot and returns the inputs
    unchanged (the paged attention function ignores them); nothing is gathered.
    Sequence lengths are committed with `commit()` after the forward pass succeeds.
    """

    def __init__(self, caches: Sequence[PagedKVCache], kernel: PagedAttentionKernel, device: torch.device) -> None:
        if not caches:
            raise ValueError("PagedDecodeBatch needs at least one sequence.")
        pool = caches[0].pool
        if any(cache.pool is not pool for cache in caches):
            raise ValueError("All sequences in a paged decode batch must share one PagedKVPool.")

        self.layers: List[Any] = []
        self._caches = list(caches)
        self._pool = pool
        self._num_layers_written = 0
        lengths = [cache.get_seq_length(0) for cache in caches]
        slots = [cache.slot(length) for cache, length in zip(caches, lengths)]
        self._block_ids = torch.tensor([b for b, _ in slots], dtype=torch.long, device=device)
        self._offsets = torch.tensor([o for _, o in slots], dtype=torch.long, device=device)
        self._past_length = max(lengths)

        tables = [cache.block_ids()[: (length // pool.block_size) + 1] for cache, length in zip(caches, lengths)]
        width = max(len(table) for table in tables)
        block_tables = torch.zeros((len(caches), width), dtype=torch.int32)
        for row, table in enumerate(tables):
            block_tables[row, : len(table)] = torch.tensor(table, dtype=torch.int32)
        self.metadata = PagedAttentionMetadata(
            pool=pool,
            block_tables=block_tables.to(device),
            context_lens=torch.tensor([length + 1 for length in lengths], dtype=torch.int32, device=device),
            kernel=kernel,
        )

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return self._num_layers_written

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if key_states.shape[0] != len(self._caches) or key_states.shape[2] != 1:
            raise ValueError(
                f"Expected keys of shape (batch={len(self._caches)}, heads, 1, dim), got {tuple(key_states.shape)}."
            )
        self._pool.write_slots(layer_idx, self._block_ids, self._offsets, key_states[:, :, 0, :], value_states[:, :, 0, :])
        self._num_layers_written = max(self._num_layers_written, layer_idx + 1)
        return key_states, value_states

    def commit(self) -> None:
        """Advance every sequence by the one token written in this step."""
        for cache in self._caches:
            cache.advance(self._num_layers_written, 1)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._past_length

    def get_max_length(self) -> Optional[int]:
        return None

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: Any = 1, layer_idx: int = 0) -> Tuple[int, int]:
        q_len = int(query_length.shape[-1]) if isinstance(query_length, torch.Tensor) else int(query_length)
        return self._past_length + q_len, 0
