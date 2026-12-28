"""Run one batched forward pass over sequences that each own a separate KV cache.

Each row of the batch belongs to one sequence with its own cache (contiguous
`KVCacheState` or `PagedKVCache`) and its own history length. New tokens arrive
left-padded to a common query length. During the forward pass, for every layer the
view

1. strips each row's left padding and appends the real new keys/values to that
   row's own cache, and
2. returns every row's full K/V left-padded with zeros to a common length.

The returned layout lines up with HuggingFace's causal mask: if the view reports a
past length P and the query length is Q, then row i's real query at padded index j
is at absolute key index P + j. `attention_mask()` hides the padding slots and
`position_ids()` gives each real token its true position in its own sequence, so the
batch computes the same values as running each sequence alone, up to floating-point
summation order.

Cost: the stack/pad copy is redone for every layer at every step. Decode steps over
paged caches avoid it when the backend has a paged-attention kernel enabled
(`microgen.runtime.paged_attention`).
"""

from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import torch

from microgen.runtime.paged_attention import PagedAttentionKernel, PagedDecodeBatch
from microgen.runtime.paged_kv import PagedKVCache

try:
    from transformers.cache_utils import Cache
except ImportError:  # pragma: no cover - transformers is a hard dependency
    Cache = object  # type: ignore[misc,assignment]


class SequenceCache(Protocol):
    """Per-sequence cache: appends new K/V and returns the full sequence K/V."""

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Optional[Dict[str, Any]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    def get_seq_length(self, layer_idx: int = 0) -> int: ...


class BatchedCacheView(Cache):
    """HuggingFace `Cache` that fans a batched forward out to per-sequence caches."""

    def __init__(self, caches: Sequence[SequenceCache], new_token_counts: Sequence[int], query_length: int) -> None:
        if len(caches) != len(new_token_counts):
            raise ValueError("caches and new_token_counts must have the same length.")
        if not caches:
            raise ValueError("BatchedCacheView needs at least one sequence.")
        if any(n < 1 or n > query_length for n in new_token_counts):
            raise ValueError(f"Each row needs 1..{query_length} new tokens, got {list(new_token_counts)}.")

        self.layers: List[Any] = []
        self._caches = list(caches)
        self._query_length = query_length
        self._query_pads = [query_length - n for n in new_token_counts]
        self._past_lengths = [cache.get_seq_length(0) for cache in self._caches]
        self._total_lengths = [past + n for past, n in zip(self._past_lengths, new_token_counts)]
        self._kv_length = max(self._total_lengths)
        self._past_length = self._kv_length - query_length

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return max(len(cache) for cache in self._caches)  # type: ignore[arg-type]

    @property
    def batch_size(self) -> int:
        return len(self._caches)

    def attention_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """(batch, kv_length) mask: 1 for each row's real tokens, 0 for left padding."""
        mask = torch.zeros((self.batch_size, self._kv_length), dtype=torch.long, device=device)
        for row, total in enumerate(self._total_lengths):
            mask[row, self._kv_length - total :] = 1
        return mask

    def position_ids(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """(batch, query_length) positions of each new token within its own sequence (0 on padding)."""
        positions = torch.zeros((self.batch_size, self._query_length), dtype=torch.long, device=device)
        for row, (pad, past) in enumerate(zip(self._query_pads, self._past_lengths)):
            positions[row, pad:] = torch.arange(past, past + self._query_length - pad, device=device)
        return positions

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if key_states.shape[0] != self.batch_size or key_states.shape[-2] != self._query_length:
            raise ValueError(
                f"Expected keys of shape (batch={self.batch_size}, heads, {self._query_length}, dim), "
                f"got {tuple(key_states.shape)}."
            )

        _, heads, _, head_dim = key_states.shape
        out_k = key_states.new_zeros((self.batch_size, heads, self._kv_length, head_dim))
        out_v = value_states.new_zeros((self.batch_size, value_states.shape[1], self._kv_length, value_states.shape[-1]))

        for row, (cache, pad, total) in enumerate(zip(self._caches, self._query_pads, self._total_lengths)):
            row_k, row_v = cache.update(
                key_states[row : row + 1, :, pad:, :], value_states[row : row + 1, :, pad:, :], layer_idx, cache_kwargs
            )
            if row_k.shape[-2] != total:
                raise RuntimeError(
                    f"Row {row} cache returned {row_k.shape[-2]} positions at layer {layer_idx}, expected {total}; "
                    "caches that evict tokens (sliding window) cannot be batched with this view."
                )
            out_k[row, :, self._kv_length - total :, :] = row_k[0].to(out_k.dtype)
            out_v[row, :, self._kv_length - total :, :] = row_v[0].to(out_v.dtype)

        return out_k, out_v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._past_length

    def get_max_length(self) -> Optional[int]:
        return None

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: Any = 1, layer_idx: int = 0) -> Tuple[int, int]:
        q_len = int(query_length.shape[-1]) if isinstance(query_length, torch.Tensor) else int(query_length)
        return self._past_length + q_len, 0


def batched_forward(
    backend: Any,
    caches: Sequence[SequenceCache],
    new_tokens: Sequence[Sequence[int]],
    pad_token_id: int = 0,
) -> torch.Tensor:
    """Feed each sequence its new tokens in one forward pass; return (batch, vocab) last-token logits.

    `backend` must implement `microgen.backends.base.BatchedInferenceBackend`. A decode
    step (one token per row) over paged caches uses the backend's paged-attention kernel
    when it has one, so K/V are read from the pool in place instead of gathered.
    """
    kernel = backend.paged_attention_kernel
    if kernel is not None and all(len(t) == 1 for t in new_tokens) and all(isinstance(c, PagedKVCache) for c in caches):
        return _paged_decode_forward(backend, kernel, caches, [t[0] for t in new_tokens])

    counts = [len(tokens) for tokens in new_tokens]
    query_length = max(counts)
    view = BatchedCacheView(caches, counts, query_length)
    device = backend.device.torch_device

    input_ids = torch.full((len(new_tokens), query_length), pad_token_id, dtype=torch.long, device=device)
    for row, tokens in enumerate(new_tokens):
        input_ids[row, query_length - len(tokens) :] = torch.tensor(list(tokens), dtype=torch.long, device=device)

    # Rows are left-padded, so the last position is every row's last real token.
    logits, _ = backend.forward(
        input_ids,
        attention_mask=view.attention_mask(device),
        cache=view,
        position_ids=view.position_ids(device),
        last_token_logits_only=True,
    )
    return logits[:, -1, :]


def _paged_decode_forward(
    backend: Any, kernel: PagedAttentionKernel, caches: Sequence[Any], tokens: Sequence[int]
) -> torch.Tensor:
    device = backend.device.torch_device
    batch = PagedDecodeBatch(caches, kernel, device)
    input_ids = torch.tensor([[token] for token in tokens], dtype=torch.long, device=device)
    position_ids = torch.tensor([[cache.get_seq_length(0)] for cache in caches], dtype=torch.long, device=device)
    logits, _ = backend.forward(input_ids, cache=batch, position_ids=position_ids, paged_attention=batch.metadata)
    batch.commit()
    return logits[:, -1, :]
