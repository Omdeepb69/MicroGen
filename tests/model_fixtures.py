"""Seeded random-initialised models for equivalence tests.

`sshleifer/tiny-gpt2` has a hidden size of 2 and near-uniform logits, so token-equality
checks on it pass vacuously or flip on argmax ties. These small random models have
well-separated logits and cover both code paths that matter: GPT-2 (Conv1D projections,
learned absolute positions) and Llama (nn.Linear, RoPE, grouped-query attention).
"""

from typing import Callable, Dict, Optional

import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM, PreTrainedModel

from microgen.backends.pytorch import PyTorchBackend
from microgen.devices import get_device

VOCAB_SIZE = 96


def random_gpt2(seed: int = 0) -> PreTrainedModel:
    torch.manual_seed(seed)
    return GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=64, n_head=4, n_positions=128, vocab_size=VOCAB_SIZE)).eval()


def random_llama(seed: int = 0) -> PreTrainedModel:
    torch.manual_seed(seed)
    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        vocab_size=VOCAB_SIZE,
    )
    return LlamaForCausalLM(config).eval()


MODEL_FACTORIES: Dict[str, Callable[[int], PreTrainedModel]] = {"gpt2": random_gpt2, "llama": random_llama}


def backend_for(name: str, seed: int = 0, device: str = "cpu") -> PyTorchBackend:
    backend = PyTorchBackend(device=get_device(device))
    backend.load_model(f"random-{name}", model_instance=MODEL_FACTORIES[name](seed))
    return backend


def kernel_device(kernel: Optional[str]) -> str:
    """Device a paged-attention kernel's test runs on.

    Compiled Triton needs CUDA tensors; without a GPU, tests/conftest.py switches Triton
    to its CPU interpreter, so CPU tensors work there.
    """
    return "cuda" if kernel == "triton" and torch.cuda.is_available() else "cpu"
