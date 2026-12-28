"""Paged KV cache: a fixed pool of KV blocks shared by all sequences, addressed by block tables.

`PagedKVCacheAllocator` owns block bookkeeping (free list, reference counts).
`PagedKVPool` owns the device tensors: for every layer one key and one value tensor of
shape (num_blocks, block_size, num_kv_heads, head_dim), allocated once on first use.
`PagedKVCache` is the per-sequence HuggingFace `Cache` that scatters new keys/values
into the sequence's blocks and gathers them back for attention.

By default attention runs on the gathered contiguous K/V with the model's stock kernel,
so every layer of every step pays a gather copy. Batched decode can instead read the
blocks in place through `microgen.runtime.paged_attention` (see `PagedDecodeBatch`).
Either way, every sequence draws fixed-size blocks from one pre-reserved pool, so there
is no external fragmentation and blocks return to the pool as soon as a sequence finishes.
"""

import hashlib
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch

try:
    from transformers.cache_utils import Cache
except ImportError:  # pragma: no cover - transformers is a hard dependency
    Cache = object  # type: ignore[misc,assignment]


@dataclass
class PhysicalBlock:
    """Represents a fixed-size physical memory block in KV cache."""
    block_id: int
    block_size: int = 16
    ref_count: int = 0
    # Set once the block is full and published for prefix sharing; its content is then immutable.
    content_hash: Optional[bytes] = None


@dataclass
class BlockTable:
    """Logical sequence to physical block mapping table for a single sequence/request."""
    sequence_id: str
    block_size: int = 16
    physical_blocks: List[PhysicalBlock] = field(default_factory=list)
    num_tokens: int = 0

    def num_blocks(self) -> int:
        """Return total number of physical blocks currently allocated to sequence."""
        return len(self.physical_blocks)

    def capacity_tokens(self) -> int:
        """Return how many tokens fit in the blocks currently held."""
        return len(self.physical_blocks) * self.block_size

    def is_last_block_full(self) -> bool:
        """Check whether the most recently allocated physical block is fully filled."""
        if not self.physical_blocks:
            return True
        return (self.num_tokens % self.block_size) == 0


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """Return the number of blocks required to hold `num_tokens` tokens."""
    return (num_tokens + block_size - 1) // block_size


def prefix_block_hashes(token_ids: Sequence[int], block_size: int, num_blocks: int) -> List[bytes]:
    """Chained SHA-256 digests of the first `num_blocks` full blocks of `token_ids`.

    Digest i covers tokens [0, (i + 1) * block_size), so equal digests mean equal
    whole prefixes, not just equal blocks.
    """
    digests: List[bytes] = []
    previous = b""
    for index in range(num_blocks):
        block = token_ids[index * block_size : (index + 1) * block_size]
        previous = hashlib.sha256(previous + b"|" + ",".join(map(str, block)).encode()).digest()
        digests.append(previous)
    return digests


class PagedKVCacheAllocator:
    """Manages pool of fixed-size physical memory blocks and handles allocation/deallocation.

    Blocks published for prefix sharing (`publish`) are not returned to the free list
    when their last reference goes; they wait in an LRU list, still findable with
    `lookup`, and are evicted only when an allocation finds the free list empty.
    """

    def __init__(self, num_blocks: int = 64, block_size: int = 16) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError(f"num_blocks and block_size must be >= 1, got {num_blocks}, {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free_blocks: Deque[PhysicalBlock] = deque(
            PhysicalBlock(block_id=i, block_size=block_size) for i in range(num_blocks)
        )
        self._allocated_blocks: Dict[int, PhysicalBlock] = {}
        self._cached: Dict[bytes, PhysicalBlock] = {}
        self._evictable: "OrderedDict[int, PhysicalBlock]" = OrderedDict()

    def get_num_free_blocks(self) -> int:
        """Return count of blocks available to allocate (free, or cached but unreferenced)."""
        return len(self._free_blocks) + len(self._evictable)

    def get_num_cached_blocks(self) -> int:
        """Return count of blocks published for prefix sharing (referenced or not)."""
        return len(self._cached)

    def is_evictable(self, block: PhysicalBlock) -> bool:
        """True if the block is cached with no references (counted as free)."""
        return block.block_id in self._evictable

    def lookup(self, content_hash: bytes) -> Optional[PhysicalBlock]:
        """Return the cached block holding the prefix with this digest, if any."""
        return self._cached.get(content_hash)

    def acquire(self, block: PhysicalBlock) -> None:
        """Take one more reference to a cached block (reviving it if it was unreferenced)."""
        if self._evictable.pop(block.block_id, None) is not None:
            block.ref_count = 1
            self._allocated_blocks[block.block_id] = block
        elif self._allocated_blocks.get(block.block_id) is block:
            block.ref_count += 1
        else:
            raise ValueError(f"Block {block.block_id} is neither allocated nor cached.")

    def publish(self, block: PhysicalBlock, content_hash: bytes) -> None:
        """Make a full, allocated block findable by `lookup`; its content must never change again."""
        if self._allocated_blocks.get(block.block_id) is not block:
            raise ValueError(f"Block {block.block_id} is not allocated by this allocator.")
        if block.content_hash is not None or content_hash in self._cached:
            return  # already published, or another block already holds this prefix
        block.content_hash = content_hash
        self._cached[content_hash] = block

    def get_num_allocated_blocks(self) -> int:
        """Return count of active allocated physical blocks."""
        return len(self._allocated_blocks)

    def can_allocate(self, num_tokens: int) -> bool:
        """Return True if a new sequence of `num_tokens` tokens fits in the free blocks."""
        return blocks_needed(num_tokens, self.block_size) <= self.get_num_free_blocks()

    def allocate_block(self) -> PhysicalBlock:
        """Allocate a single physical block, evicting the least recently freed cached block if needed."""
        if self._free_blocks:
            block = self._free_blocks.popleft()
        elif self._evictable:
            _, block = self._evictable.popitem(last=False)
            del self._cached[block.content_hash]  # type: ignore[arg-type]
            block.content_hash = None
        else:
            raise MemoryError(f"PagedKVCacheAllocator out of physical memory blocks (max={self.num_blocks}).")

        block.ref_count = 1
        self._allocated_blocks[block.block_id] = block
        return block

    def free_block(self, block: PhysicalBlock) -> None:
        """Decrement a block's reference count, returning it to the pool when it reaches zero."""
        if self._allocated_blocks.get(block.block_id) is not block:
            raise ValueError(f"Block {block.block_id} is not allocated by this allocator (double free?).")

        block.ref_count -= 1
        if block.ref_count <= 0:
            block.ref_count = 0
            del self._allocated_blocks[block.block_id]
            if block.content_hash is not None:
                self._evictable[block.block_id] = block
            else:
                self._free_blocks.append(block)

    def ensure_capacity(self, block_table: BlockTable, num_tokens: int) -> None:
        """Grow `block_table` so it can hold `num_tokens` tokens; allocates all-or-nothing."""
        missing = blocks_needed(num_tokens, self.block_size) - block_table.num_blocks()
        if missing <= 0:
            return
        if missing > self.get_num_free_blocks():
            raise MemoryError(
                f"Insufficient free physical blocks: needed {missing}, available {self.get_num_free_blocks()}."
            )
        for _ in range(missing):
            block_table.physical_blocks.append(self.allocate_block())

    def allocate_sequence(self, sequence_id: str, prompt_token_count: int) -> BlockTable:
        """Allocate physical blocks for a new sequence given initial prompt token count."""
        block_table = BlockTable(sequence_id=sequence_id, block_size=self.block_size)
        self.ensure_capacity(block_table, prompt_token_count)
        block_table.num_tokens = prompt_token_count
        return block_table

    def append_token(self, block_table: BlockTable) -> None:
        """Append 1 token to sequence, allocating a new physical block if the last block is full."""
        self.ensure_capacity(block_table, block_table.num_tokens + 1)
        block_table.num_tokens += 1

    def free_sequence(self, block_table: BlockTable) -> None:
        """Free all physical blocks associated with a sequence."""
        for block in block_table.physical_blocks:
            self.free_block(block)
        block_table.physical_blocks.clear()
        block_table.num_tokens = 0


class PagedKVPool:
    """Owns the per-layer K/V block tensors and the allocator that hands out their blocks.

    Layer tensors are created lazily on the first write to that layer, because head count,
    head dim, dtype and device are only known once the model produces keys. Each block id
    addresses the same slot in every layer.
    """

    def __init__(self, num_blocks: int = 256, block_size: int = 16) -> None:
        self.allocator = PagedKVCacheAllocator(num_blocks=num_blocks, block_size=block_size)
        self._keys: List[Optional[torch.Tensor]] = []
        self._values: List[Optional[torch.Tensor]] = []

    @property
    def block_size(self) -> int:
        return self.allocator.block_size

    @property
    def num_blocks(self) -> int:
        return self.allocator.num_blocks

    def _layer_tensors(self, layer_idx: int, like: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        while len(self._keys) <= layer_idx:
            self._keys.append(None)
            self._values.append(None)
        keys = self._keys[layer_idx]
        values = self._values[layer_idx]
        if keys is None or values is None:
            _, num_heads, _, head_dim = like.shape
            shape = (self.num_blocks, self.block_size, num_heads, head_dim)
            keys = torch.zeros(shape, dtype=like.dtype, device=like.device)
            values = torch.zeros(shape, dtype=like.dtype, device=like.device)
            self._keys[layer_idx] = keys
            self._values[layer_idx] = values
        elif keys.shape[2] != like.shape[1] or keys.shape[3] != like.shape[3] or keys.dtype != like.dtype:
            raise ValueError(
                f"Layer {layer_idx} pool holds heads={keys.shape[2]}, head_dim={keys.shape[3]}, dtype={keys.dtype}; "
                f"got keys with shape {tuple(like.shape)} and dtype {like.dtype}."
            )
        return keys, values

    def _slots(self, block_table: BlockTable, start: int, stop: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(start, stop, device=device)
        block_ids = torch.tensor([b.block_id for b in block_table.physical_blocks], device=device, dtype=torch.long)
        return block_ids[positions // self.block_size], positions % self.block_size

    def write(
        self,
        layer_idx: int,
        block_table: BlockTable,
        start: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> None:
        """Store (1, heads, T, head_dim) keys/values at token positions [start, start+T)."""
        keys, values = self._layer_tensors(layer_idx, key_states)
        stop = start + key_states.shape[-2]
        if stop > block_table.capacity_tokens():
            raise MemoryError(
                f"Sequence {block_table.sequence_id} holds {block_table.capacity_tokens()} token slots, "
                f"cannot write up to position {stop}."
            )
        block_idx, offsets = self._slots(block_table, start, stop, keys.device)
        keys[block_idx, offsets] = key_states[0].transpose(0, 1).to(keys.dtype)  # (T, heads, head_dim)
        values[block_idx, offsets] = value_states[0].transpose(0, 1).to(values.dtype)

    def write_slots(
        self, layer_idx: int, block_ids: torch.Tensor, offsets: torch.Tensor, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        """Store one token per row: (N, heads, head_dim) keys/values at (block_ids[i], offsets[i])."""
        keys, values = self._layer_tensors(layer_idx, key_states.unsqueeze(2))
        keys[block_ids, offsets] = key_states.to(keys.dtype)
        values[block_ids, offsets] = value_states.to(values.dtype)

    def layer(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the (num_blocks, block_size, heads, head_dim) key and value tensors of a layer."""
        keys = self._keys[layer_idx] if layer_idx < len(self._keys) else None
        values = self._values[layer_idx] if layer_idx < len(self._values) else None
        if keys is None or values is None:
            raise RuntimeError(f"Layer {layer_idx} of the paged pool has never been written.")
        return keys, values

    def gather(self, layer_idx: int, block_table: BlockTable, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the first `length` tokens of the sequence as contiguous (1, heads, length, head_dim)."""
        keys, values = self.layer(layer_idx)
        num_blocks = blocks_needed(length, self.block_size)
        block_ids = torch.tensor(
            [b.block_id for b in block_table.physical_blocks[:num_blocks]], device=keys.device, dtype=torch.long
        )

        def _contiguous(pool: torch.Tensor) -> torch.Tensor:
            blocks = pool.index_select(0, block_ids)  # (n, block_size, heads, head_dim)
            n, block_size, heads, head_dim = blocks.shape
            flat = blocks.reshape(n * block_size, heads, head_dim)[:length]
            return flat.transpose(0, 1).unsqueeze(0)

        return _contiguous(keys), _contiguous(values)

    def reserved_bytes(self) -> int:
        """Bytes held by the materialised layer tensors (the whole pool, used or not)."""
        return sum(t.numel() * t.element_size() for t in self._keys + self._values if t is not None)

    def bytes_per_block(self) -> int:
        """Bytes one block occupies across all materialised layers."""
        return self.reserved_bytes() // self.num_blocks if self._keys else 0


class PagedKVCache(Cache):
    """Per-sequence HuggingFace cache whose K/V live in a shared `PagedKVPool`.

    Supports batch size 1; batching across sequences is done by
    `microgen.runtime.batched_cache.BatchedCacheView`.
    """

    def __init__(self, pool: PagedKVPool, sequence_id: str) -> None:
        self.layers: List[Any] = []
        self._pool = pool
        self.block_table = BlockTable(sequence_id=sequence_id, block_size=pool.block_size)
        self._layer_lengths: List[int] = []
        self._shared_length = 0  # leading tokens held in shared, immutable blocks

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self._layer_lengths)

    @property
    def shared_length(self) -> int:
        """Leading tokens whose K/V come from shared prefix blocks (already computed)."""
        return self._shared_length

    def attach_shared_prefix(self, blocks: Sequence[PhysicalBlock]) -> None:
        """Start the sequence with already-computed shared blocks, taking a reference to each.

        Must be called on an empty cache. The blocks are never written by this sequence.
        """
        if self.block_table.physical_blocks or self._layer_lengths:
            raise RuntimeError("attach_shared_prefix() must be called before anything is stored.")
        for block in blocks:
            self._pool.allocator.acquire(block)
            self.block_table.physical_blocks.append(block)
        self._shared_length = len(blocks) * self._pool.block_size
        self.block_table.num_tokens = self._shared_length

    def reserve(self, num_tokens: int) -> None:
        """Allocate blocks up front so the sequence can grow to `num_tokens` without allocation."""
        self._pool.allocator.ensure_capacity(self.block_table, num_tokens)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new keys/values for `layer_idx` and return the full sequence K/V."""
        if key_states.shape[0] != 1:
            raise ValueError(f"PagedKVCache holds one sequence; got batch size {key_states.shape[0]}.")
        while len(self._layer_lengths) <= layer_idx:
            self._layer_lengths.append(self._shared_length)

        start = self._layer_lengths[layer_idx]
        stop = start + key_states.shape[-2]
        self._pool.allocator.ensure_capacity(self.block_table, stop)
        self.block_table.num_tokens = max(self.block_table.num_tokens, stop)
        self._pool.write(layer_idx, self.block_table, start, key_states, value_states)
        self._layer_lengths[layer_idx] = stop
        return self._pool.gather(layer_idx, self.block_table, stop)

    def get_layer(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the stored (1, heads, length, head_dim) keys and values for one layer."""
        return self._pool.gather(layer_idx, self.block_table, self._layer_lengths[layer_idx])

    @property
    def pool(self) -> "PagedKVPool":
        return self._pool

    def block_ids(self) -> List[int]:
        """Physical block ids of the sequence, in logical order."""
        return [block.block_id for block in self.block_table.physical_blocks]

    def slot(self, position: int) -> Tuple[int, int]:
        """Return (block id, offset in block) where token `position` is stored."""
        if position >= self.block_table.capacity_tokens():
            raise MemoryError(
                f"Sequence {self.block_table.sequence_id} holds {self.block_table.capacity_tokens()} token slots, "
                f"cannot address position {position}."
            )
        block = self.block_table.physical_blocks[position // self._pool.block_size]
        return block.block_id, position % self._pool.block_size

    def advance(self, num_layers: int, num_tokens: int) -> None:
        """Record that `num_tokens` new tokens were written in place to all `num_layers` layers."""
        length = self.get_seq_length(0) + num_tokens
        self._layer_lengths = [length] * num_layers
        self.block_table.num_tokens = max(self.block_table.num_tokens, length)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < len(self._layer_lengths):
            return self._layer_lengths[layer_idx]
        return self._shared_length

    def get_max_length(self) -> Optional[int]:
        return None

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_mask_sizes(self, query_length: Any = 1, layer_idx: int = 0) -> Tuple[int, int]:
        q_len = int(query_length.shape[-1]) if isinstance(query_length, torch.Tensor) else int(query_length)
        return self.get_seq_length(layer_idx) + q_len, 0

    def rollback(self, num_tokens: int) -> None:
        """Discard the last `num_tokens` tokens from every layer.

        Blocks stay reserved for the sequence (they are typically refilled immediately, e.g.
        by speculative decoding) and return to the pool on `release()`.
        """
        if num_tokens <= 0:
            return
        new_length = max(0, self.get_seq_length(0) - num_tokens)
        if new_length < self._shared_length:
            raise ValueError(
                f"Cannot roll back to {new_length} tokens: the first {self._shared_length} are shared prefix blocks."
            )
        self._layer_lengths = [min(length, new_length) for length in self._layer_lengths]
        self.block_table.num_tokens = new_length

    def get_memory_usage_bytes(self) -> int:
        """Bytes of pool blocks this sequence holds."""
        return self.block_table.num_blocks() * self._pool.bytes_per_block()

    def release(self) -> None:
        """Return all blocks to the pool."""
        self._pool.allocator.free_sequence(self.block_table)
        self._layer_lengths = []
        self._shared_length = 0

    def reset(self) -> None:
        self.release()


class PagedKVCacheManager:
    """Per-request lifecycle for paged caches sharing one pool (same interface as `KVCacheManager`).

    With `enable_prefix_caching`, full KV blocks are shared between requests whose token
    sequences start the same way (vLLM-style automatic prefix caching):

    - `publish_prefix` makes a request's full, computed blocks findable by a digest of
      the whole prefix they end.
    - `allocate(..., prompt_ids)` starts a new request with the longest run of cached
      blocks matching its prompt, so prefill starts after them.

    Only full blocks are shared, and a sequence only writes past its shared blocks, so
    shared blocks never change and need no copy-on-write. Unreferenced cached blocks
    stay in the pool (counted as free) until an allocation evicts them, least recently
    freed first, so cached prefixes live inside the pool's memory budget.
    """

    def __init__(self, pool: PagedKVPool, enable_prefix_caching: bool = False) -> None:
        self.pool = pool
        self.enable_prefix_caching = enable_prefix_caching
        self._caches: Dict[str, PagedKVCache] = {}

    def _matching_blocks(self, prompt_ids: Optional[Sequence[int]]) -> List[PhysicalBlock]:
        if not self.enable_prefix_caching or not prompt_ids:
            return []
        # Keep at least one prompt token to compute, so prefill yields next-token logits.
        max_blocks = (len(prompt_ids) - 1) // self.pool.block_size
        blocks: List[PhysicalBlock] = []
        for digest in prefix_block_hashes(prompt_ids, self.pool.block_size, max_blocks):
            block = self.pool.allocator.lookup(digest)
            if block is None:
                break
            blocks.append(block)
        return blocks

    def can_allocate(self, max_seq_len: int, prompt_ids: Optional[Sequence[int]] = None) -> bool:
        """Return True if a request needing up to `max_seq_len` tokens can be admitted now."""
        allocator = self.pool.allocator
        shared = self._matching_blocks(prompt_ids)
        # Reviving an unreferenced cached block consumes one of the blocks counted as free.
        revived = sum(1 for block in shared if allocator.is_evictable(block))
        needed = blocks_needed(max_seq_len, self.pool.block_size) - len(shared)
        return needed <= allocator.get_num_free_blocks() - revived

    def fits_at_all(self, max_seq_len: int) -> bool:
        """Return True if a request of `max_seq_len` tokens could ever fit in an empty pool."""
        return blocks_needed(max_seq_len, self.pool.block_size) <= self.pool.num_blocks

    def allocate(
        self, request_id: str, max_seq_len: int = 2048, prompt_ids: Optional[Sequence[int]] = None
    ) -> PagedKVCache:
        """Create (or return the existing) cache, reserving blocks for `max_seq_len` tokens.

        With prefix caching and `prompt_ids`, the cache starts with the matching shared
        blocks (see `cached_prefix_length`). Raises MemoryError if the pool cannot hold
        the reservation, leaving the pool unchanged.
        """
        existing = self._caches.get(request_id)
        if existing is not None:
            return existing
        cache = PagedKVCache(self.pool, sequence_id=request_id)
        cache.attach_shared_prefix(self._matching_blocks(prompt_ids))
        try:
            cache.reserve(max_seq_len)
        except MemoryError:
            cache.release()
            raise
        self._caches[request_id] = cache
        return cache

    def cached_prefix_length(self, request_id: str) -> int:
        """Prompt tokens of `request_id` whose K/V were found in shared blocks."""
        cache = self._caches.get(request_id)
        return cache.shared_length if cache is not None else 0

    def ensure_capacity(self, request_id: str, num_tokens: int) -> bool:
        """Grow the request's blocks to hold `num_tokens` tokens; False (and no change) if the pool is full."""
        cache = self._caches.get(request_id)
        if cache is None:
            raise KeyError(f"No paged KV cache for request {request_id!r}.")
        try:
            cache.reserve(num_tokens)
        except MemoryError:
            return False
        return True

    def publish_prefix(self, request_id: str, token_ids: Sequence[int]) -> None:
        """Share the request's full blocks whose K/V are computed, keyed by `token_ids`.

        `token_ids` must be the tokens stored in the cache, in order. No-op unless prefix
        caching is enabled.
        """
        cache = self._caches.get(request_id)
        if not self.enable_prefix_caching or cache is None:
            return
        computed = min(len(token_ids), cache.get_seq_length(0))
        num_full = computed // self.pool.block_size
        blocks = cache.block_table.physical_blocks
        for block, digest in zip(blocks, prefix_block_hashes(token_ids, self.pool.block_size, num_full)):
            self.pool.allocator.publish(block, digest)

    def get(self, request_id: str) -> Optional[PagedKVCache]:
        return self._caches.get(request_id)

    def free(self, request_id: str) -> bool:
        cache = self._caches.pop(request_id, None)
        if cache is None:
            return False
        cache.release()
        return True

    def get_total_memory_usage_bytes(self) -> int:
        return sum(cache.get_memory_usage_bytes() for cache in self._caches.values())

    def active_requests_count(self) -> int:
        return len(self._caches)

    def clear(self) -> None:
        for request_id in list(self._caches):
            self.free(request_id)
