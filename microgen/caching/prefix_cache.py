"""Prefix KV cache: reuse precomputed KV states for prompts that start with a cached token sequence.

Entries are keyed by the SHA-256 of their token sequence and indexed by length. A
lookup hashes the query's prefix once per distinct cached length (longest first)
and confirms a hash hit by comparing tokens. That makes it a dictionary lookup, not
a scan over every entry.

Entries hold KV snapshots owned by the cache. Use `snapshot_prefix` to build one, and
`restore_prefix` to copy one into a request's own cache. Never hand a cached state
to a model directly: decoding would append to it and corrupt the entry.
"""

import hashlib
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

from microgen.runtime.kv_cache import KVCacheState


def compute_token_hash(token_ids: List[int]) -> str:
    """Compute a SHA256 hex digest for a sequence of token IDs."""
    token_bytes = ",".join(str(tid) for tid in token_ids).encode("utf-8")
    return hashlib.sha256(token_bytes).hexdigest()


def snapshot_prefix(cache: Any, num_tokens: int) -> KVCacheState:
    """Copy the first `num_tokens` positions of every layer of `cache` into a new `KVCacheState`.

    `cache` must expose `get_layer(layer_idx)` and `len()` (KVCacheState, PagedKVCache).
    """
    snapshot = KVCacheState(max_seq_len=num_tokens)
    for layer_idx in range(len(cache)):
        keys, values = cache.get_layer(layer_idx)
        if keys.shape[-2] < num_tokens:
            raise ValueError(f"Layer {layer_idx} holds {keys.shape[-2]} positions, cannot snapshot {num_tokens}.")
        snapshot.update(keys[..., :num_tokens, :].clone(), values[..., :num_tokens, :].clone(), layer_idx)
    return snapshot


def restore_prefix(snapshot: KVCacheState, destination: Any, num_tokens: int) -> None:
    """Append the first `num_tokens` positions of `snapshot` to an empty `destination` cache."""
    if destination.get_seq_length(0) != 0:
        raise ValueError("restore_prefix requires an empty destination cache.")
    for layer_idx in range(len(snapshot)):
        keys, values = snapshot.get_layer(layer_idx)
        destination.update(keys[..., :num_tokens, :], values[..., :num_tokens, :], layer_idx)


class PrefixKVCache:
    """Stores KV snapshots indexed by their exact token sequence, with FIFO eviction."""

    def __init__(self, max_capacity: int = 100) -> None:
        if max_capacity < 1:
            raise ValueError(f"max_capacity must be >= 1, got {max_capacity}")
        self.max_capacity = max_capacity
        self._cache: "OrderedDict[str, Tuple[List[int], KVCacheState]]" = OrderedDict()
        self._keys_by_length: Dict[int, Set[str]] = {}

    @property
    def size(self) -> int:
        """Return the number of stored prefix cache entries."""
        return len(self._cache)

    def insert(self, token_ids: List[int], kv_cache_state: KVCacheState) -> str:
        """Insert a precomputed KV cache state for a sequence of token IDs.

        Returns the computed cache key hash string.
        """
        if not token_ids:
            raise ValueError("Cannot cache empty token sequence.")

        cache_key = compute_token_hash(token_ids)
        if cache_key not in self._cache and len(self._cache) >= self.max_capacity:
            self._evict_oldest()

        self._cache[cache_key] = (list(token_ids), kv_cache_state)
        self._keys_by_length.setdefault(len(token_ids), set()).add(cache_key)
        return cache_key

    def _evict_oldest(self) -> None:
        oldest_key, (tokens, _) = self._cache.popitem(last=False)
        keys = self._keys_by_length[len(tokens)]
        keys.discard(oldest_key)
        if not keys:
            del self._keys_by_length[len(tokens)]

    def contains(self, token_ids: List[int]) -> bool:
        """Return True if exactly this token sequence is cached."""
        return compute_token_hash(token_ids) in self._cache

    def get(self, cache_key: str) -> Optional[KVCacheState]:
        """Lookup a cached KV state by exact hash key."""
        entry = self._cache.get(cache_key)
        return entry[1] if entry is not None else None

    def match_prefix(self, token_ids: List[int]) -> Optional[Tuple[int, KVCacheState]]:
        """Find the longest cached token sequence that is a prefix of `token_ids`.

        Returns (matched_prefix_length, cached_kv_state) or None if no match is found.
        """
        if not token_ids:
            return None

        for length in sorted(self._keys_by_length, reverse=True):
            if length > len(token_ids):
                continue
            candidate = compute_token_hash(token_ids[:length])
            entry = self._cache.get(candidate)
            if entry is not None and entry[0] == token_ids[:length]:
                return length, entry[1]
        return None

    def clear(self) -> None:
        """Clear all entries from the prefix cache."""
        self._cache.clear()
        self._keys_by_length.clear()
