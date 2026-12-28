"""Quantization and tensor parallelism must actually rewrite GPT-2 (Conv1D) and Llama (nn.Linear) layers."""

import copy

import pytest
import torch

from microgen.backends import PyTorchBackend, QuantizedPyTorchBackend, TensorParallelPyTorchBackend
from microgen.backends.parallel import ColumnParallelLinear, RowParallelLinear
from microgen.backends.pytorch import filtered_probabilities, sample_from_logits
from microgen.backends.quantized import QuantizedLinear
from tests.model_fixtures import MODEL_FACTORIES, VOCAB_SIZE

# 2 layers x (QKV, attn out, MLP up, MLP down) for GPT-2; 2 x (q, k, v, o, gate, up, down) for Llama.
EXPECTED_TP_LAYERS = {"gpt2": 8, "llama": 14}


def _logits(backend, ids):
    logits, _ = backend.forward(ids)
    return logits


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
def test_tensor_parallel_shards_projections_and_preserves_logits(model_name):
    model = MODEL_FACTORIES[model_name](0)
    ids = torch.randint(0, VOCAB_SIZE, (1, 9), generator=torch.Generator().manual_seed(0))
    base = PyTorchBackend()
    base.load_model("ref", model_instance=copy.deepcopy(model))

    tp = TensorParallelPyTorchBackend(world_size=2)
    tp.load_model("tp", model_instance=copy.deepcopy(model))

    sharded = [m for m in tp.model.modules() if isinstance(m, (ColumnParallelLinear, RowParallelLinear))]
    assert len(sharded) == EXPECTED_TP_LAYERS[model_name] == tp.num_sharded_layers
    assert all(len(m.shards) == 2 for m in sharded)
    torch.testing.assert_close(_logits(tp, ids), _logits(base, ids), atol=1e-5, rtol=0)


def test_tensor_parallel_places_shards_on_rank_devices():
    weight = torch.randn(8, 4)
    devices = [torch.device("cpu"), torch.device("cpu")]
    layer = ColumnParallelLinear(weight, None, world_size=2, devices=devices)
    assert [s.weight.device for s in layer.shards] == devices
    assert all(s.weight.dtype == weight.dtype for s in layer.shards)
    with pytest.raises(ValueError, match="Expected 2 shard devices"):
        ColumnParallelLinear(weight, None, world_size=2, devices=devices[:1])


@pytest.mark.parametrize("model_name", ["gpt2", "llama"])
@pytest.mark.parametrize("quant_type", ["int8", "fp8"])
def test_quantization_rewrites_layers_reduces_weight_bytes_and_tracks_logits(model_name, quant_type):
    model = MODEL_FACTORIES[model_name](0)
    ids = torch.randint(0, VOCAB_SIZE, (1, 9), generator=torch.Generator().manual_seed(0))
    base = PyTorchBackend()
    base.load_model("ref", model_instance=copy.deepcopy(model))
    quant = QuantizedPyTorchBackend(quant_type=quant_type)
    quant.load_model("q", model_instance=copy.deepcopy(model))

    layers = [m for m in quant.model.modules() if isinstance(m, QuantizedLinear)]
    assert len(layers) == quant.num_quantized_layers > 0
    expected_dtype = torch.int8 if quant_type == "int8" else torch.float8_e4m3fn
    assert all(layer.weight_int8.dtype == expected_dtype for layer in layers)
    assert quant.get_memory_usage()["model_weight_bytes"] < base.get_memory_usage()["model_weight_bytes"]

    similarity = torch.nn.functional.cosine_similarity(
        _logits(quant, ids).flatten(), _logits(base, ids).flatten(), dim=0
    )
    assert similarity > 0.99


def test_quantization_leaves_tied_lm_head_in_full_precision():
    model = MODEL_FACTORIES["gpt2"](0)
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    quant = QuantizedPyTorchBackend()
    quant.load_model("q", model_instance=model)
    assert isinstance(quant.model.lm_head, torch.nn.Linear)
    assert quant.model.lm_head.weight.data_ptr() == quant.model.transformer.wte.weight.data_ptr()


def test_unknown_quant_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported quant_type"):
        QuantizedPyTorchBackend(quant_type="int4")


def test_sampler_is_greedy_only_at_zero_temperature():
    logits = torch.tensor([[0.0, 0.0, -1e9]])
    gen = torch.Generator().manual_seed(0)
    draws = {int(sample_from_logits(logits, temperature=1.0, generator=gen)) for _ in range(64)}
    assert draws == {0, 1}
    assert int(sample_from_logits(torch.tensor([[0.1, 0.5, 0.2]]), temperature=0.0)) == 1


def test_top_k_and_top_p_truncate_the_distribution():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    top_k = filtered_probabilities(logits, temperature=1.0, top_k=2)
    assert torch.count_nonzero(top_k) == 2
    top_p = filtered_probabilities(logits, temperature=1.0, top_p=0.7)
    # 0.5 alone is below 0.7, so the token that crosses the threshold (0.3) is kept too.
    assert torch.nonzero(top_p[0]).flatten().tolist() == [0, 1]


def test_model_loading_does_not_trust_remote_code_by_default(monkeypatch):
    captured = {}

    class FakeModel(torch.nn.Module):
        def to(self, *args, **kwargs):
            return self

    def fake_from_pretrained(name, **kwargs):
        captured.update(kwargs)
        return FakeModel()

    monkeypatch.setattr("microgen.backends.pytorch.AutoModelForCausalLM.from_pretrained", fake_from_pretrained)
    PyTorchBackend().load_model("some/repo")
    assert captured["trust_remote_code"] is False
    PyTorchBackend().load_model("some/repo", trust_remote_code=True)
    assert captured["trust_remote_code"] is True
