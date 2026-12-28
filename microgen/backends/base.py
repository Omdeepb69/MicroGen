"""Inference backend protocol abstraction."""

from typing import Protocol, Tuple, Optional, Any, Dict, runtime_checkable
import torch
from microgen.devices.base import Device


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol for LLM inference runtime backends (PyTorch, ONNX, etc.)."""

    @property
    def device(self) -> Device:
        """Return the target hardware device for this backend."""
        ...

    def load_model(self, model_name_or_path: str) -> None:
        """Load causal LM model weights onto target hardware device."""
        ...

    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Perform initial prompt prefill pass, returning (logits, updated_cache)."""
        ...

    def decode(
        self,
        token_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Perform single-token decode pass, returning (logits, updated_cache)."""
        ...

    def get_memory_usage(self) -> Dict[str, Any]:
        """Return memory consumption statistics for active model & backend."""
        ...


@runtime_checkable
class BatchedInferenceBackend(InferenceBackend, Protocol):
    """Backend that additionally supports full-sequence forward passes and sampling.

    Required by the continuous batching scheduler (batched forward with explicit
    position IDs) and speculative decoding (scores every draft position at once).
    """

    @property
    def max_sequence_length(self) -> Optional[int]:
        """Maximum positions (prompt + generated tokens) the model supports, or None if unbounded/unknown."""
        ...

    @property
    def paged_attention_kernel(self) -> Optional[Any]:
        """Kernel for batched decode over paged caches (`microgen.runtime.paged_attention`), or None."""
        ...

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
        paged_attention: Optional[Any] = None,
        last_token_logits_only: bool = False,
    ) -> Tuple[torch.Tensor, Any]:
        """Run the model over input_ids, returning (logits, updated_cache).

        Logits cover every position, or only the last one with `last_token_logits_only`.

        `paged_attention` (a `PagedAttentionMetadata`) is only passed when
        `paged_attention_kernel` is not None.
        """
        ...

    def sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
    ) -> torch.Tensor:
        """Sample one token per row; greedy when temperature <= 0."""
        ...
