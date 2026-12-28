"""PyTorch inference backend implementation."""

import inspect
import logging
from typing import Dict, Any, Tuple, Optional
import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from microgen.runtime.paged_attention import (
    PagedAttentionKernel,
    PagedAttentionMetadata,
    register_attention_implementation,
    select_paged_attention_kernel,
)
from microgen.devices import Device, get_device
from microgen.backends.base import InferenceBackend

logger = logging.getLogger(__name__)


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample one token per row from `logits` of shape (batch, vocab).

    `temperature <= 0` selects greedy decoding. Otherwise tokens are drawn from the
    temperature-scaled distribution, optionally truncated by `top_k > 0` and/or
    nucleus `0 < top_p < 1`. Returns a (batch, 1) LongTensor.
    """
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    probs = filtered_probabilities(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def filtered_probabilities(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
) -> torch.Tensor:
    """Return the sampling distribution induced by temperature, top-k and top-p on `logits`."""
    if temperature <= 0.0:
        raise ValueError("filtered_probabilities requires temperature > 0; greedy decoding has no distribution.")

    scaled = logits.float() / temperature

    if top_k > 0:
        top_k = min(top_k, scaled.size(-1))
        kth_value = torch.topk(scaled, top_k)[0][..., -1, None]
        scaled = scaled.masked_fill(scaled < kth_value, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_to_remove = cumulative_probs > top_p
        # Shift right so the token that crosses the threshold is kept.
        sorted_to_remove[..., 1:] = sorted_to_remove[..., :-1].clone()
        sorted_to_remove[..., 0] = False
        to_remove = sorted_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_to_remove)
        scaled = scaled.masked_fill(to_remove, float("-inf"))

    return torch.softmax(scaled, dim=-1)


class PyTorchBackend(InferenceBackend):
    """PyTorch execution backend for Causal LM inference across CPU and CUDA devices."""

    def __init__(self, device: Optional[Device] = None) -> None:
        self._device: Device = device if device is not None else get_device("cpu")
        self._model: Optional[PreTrainedModel] = None
        self._model_name: Optional[str] = None
        self._paged_attention_kernel: Optional[PagedAttentionKernel] = None
        self._supports_logits_to_keep = False

    @property
    def device(self) -> Device:
        """Return the target hardware device."""
        return self._device

    @property
    def model(self) -> Optional[PreTrainedModel]:
        """Return loaded HuggingFace model instance."""
        return self._model

    @property
    def max_sequence_length(self) -> Optional[int]:
        """Positions the model supports (prompt + generated), or None if its config declares none."""
        return model_context_limit(self._model) if self._model is not None else None

    @property
    def paged_attention_kernel(self) -> Optional[PagedAttentionKernel]:
        """Kernel used for batched decode over paged caches, or None to use the gather path."""
        return self._paged_attention_kernel

    def enable_paged_attention(self, kernel: str = "auto") -> str:
        """Run batched decode over paged caches with a paged-attention kernel; returns the kernel name.

        Switches the model to the `microgen_paged` attention implementation, which behaves
        exactly like SDPA for every call that does not carry paged metadata.
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")
        name, self._paged_attention_kernel = select_paged_attention_kernel(kernel, self._device.torch_device)
        self._model.set_attn_implementation(register_attention_implementation())
        return name

    def disable_paged_attention(self) -> None:
        """Return batched decode over paged caches to the gather path.

        The model keeps the `microgen_paged` implementation, which is plain SDPA when no
        paged metadata is passed.
        """
        self._paged_attention_kernel = None

    def load_model(
        self,
        model_name_or_path: str,
        model_instance: Optional[PreTrainedModel] = None,
        trust_remote_code: bool = False,
    ) -> None:
        """Load causal LM weights onto target hardware device.

        `trust_remote_code` executes Python shipped inside the model repository; it is
        off by default because model repositories are untrusted input.
        """
        if model_instance is not None:
            self._model = model_instance.to(self._device.torch_device)
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                trust_remote_code=trust_remote_code,
            ).to(self._device.torch_device)

        self._model.eval()
        self._model_name = model_name_or_path
        self._supports_logits_to_keep = "logits_to_keep" in inspect.signature(self._model.forward).parameters
        if not self._supports_logits_to_keep:
            logger.info(
                "model forward has no logits_to_keep; last-token-only calls compute logits for every position",
                extra={"model": model_name_or_path},
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
        paged_attention: Optional[PagedAttentionMetadata] = None,
        last_token_logits_only: bool = False,
    ) -> Tuple[torch.Tensor, Any]:
        """Run the model over `input_ids`, returning logits and the cache.

        Logits cover every position, or with `last_token_logits_only` just the last one
        (shape (batch, 1, vocab)), which skips the LM head for the rest of a prompt.
        `paged_attention` carries block tables for a paged decode step; it requires
        `enable_paged_attention()`.
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        input_ids = self._device.to_device(input_ids)
        if attention_mask is not None:
            attention_mask = self._device.to_device(attention_mask)
        if position_ids is not None:
            position_ids = self._device.to_device(position_ids)

        extra: Dict[str, Any] = {}
        if paged_attention is not None:
            if self._paged_attention_kernel is None:
                raise RuntimeError("paged_attention metadata given but enable_paged_attention() was not called.")
            extra["paged_attention"] = paged_attention
        if last_token_logits_only and self._supports_logits_to_keep:
            extra["logits_to_keep"] = 1

        with torch.no_grad():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                **extra,
            )

        updated_cache = getattr(outputs, "past_key_values", cache)
        return outputs.logits, updated_cache

    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Perform prompt prefill, returning last-position logits and the updated cache."""
        logits, updated_cache = self.forward(input_ids, attention_mask, cache, position_ids)
        return logits[:, -1, :], updated_cache

    def decode(
        self,
        token_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Perform single token decode step using cached KV states."""
        logits, updated_cache = self.forward(token_ids, attention_mask, cache, position_ids)
        return logits[:, -1, :], updated_cache

    def sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
    ) -> torch.Tensor:
        """Sample next token from logits (greedy when temperature <= 0)."""
        return sample_from_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)

    def get_memory_usage(self) -> Dict[str, Any]:
        """Return device memory metrics plus the bytes held by model parameters and buffers."""
        info = dict(self._device.get_memory_info())
        if self._model is not None:
            info["model_weight_bytes"] = model_storage_bytes(self._model)
        return info


def model_context_limit(model: torch.nn.Module) -> Optional[int]:
    """Return the maximum number of positions declared by a HuggingFace model config, if any."""
    config = getattr(model, "config", None)
    for attr in ("n_positions", "max_position_embeddings"):
        value = getattr(config, attr, None)
        if isinstance(value, int):
            return value
    return None


def model_storage_bytes(model: torch.nn.Module) -> int:
    """Return bytes held by a module's parameters and buffers, counting shared storage once."""
    seen: set = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        key = (tensor.device, tensor.untyped_storage().data_ptr())
        if key in seen:
            continue
        seen.add(key)
        total += tensor.untyped_storage().nbytes()
    return total
