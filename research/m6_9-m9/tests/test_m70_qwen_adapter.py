import pytest
import torch

from alice.core.qwen import QwenCoreAdapter, QwenGenerationConfig, verify_qwen_checkpoint


@pytest.fixture
def adapter():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = transformers.Qwen3ForCausalLM(config)
    return QwenCoreAdapter(model, None, {}, insertion_layers=(0, 1))


def test_bridge_preserves_backward_through_frozen_core(adapter):
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    core_hash = adapter.weight_sha256()
    baseline = adapter(ids, mask, output_hidden_states=True, logits_to_keep=1)
    assert len(baseline.hidden_states) == 4
    assert baseline.past_key_values is None
    adapter.train()
    assert not adapter.model.training

    parameter = torch.linspace(-0.1, 0.1, adapter.hidden_size).requires_grad_()
    calls = []

    def bridge(layer, hidden):
        calls.append(layer)
        return parameter.expand_as(hidden)

    output = adapter(ids, mask, bridge_hook=bridge, logits_to_keep=torch.tensor([2]))
    output.logits.square().mean().backward()
    assert calls == [0, 1]
    assert not torch.equal(output.logits, baseline.logits)
    assert parameter.grad is not None and parameter.grad.norm() > 0
    assert all(not tensor.requires_grad and tensor.grad is None for tensor in adapter.parameters())
    assert adapter.weight_sha256() == core_hash


def test_generation_recomputes_prefix_and_cleans_up_hooks(adapter):
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    generation = QwenGenerationConfig(max_new_tokens=3)
    rng_state = torch.random.get_rng_state()
    baseline = adapter.generate(ids, mask, generation=generation)
    assert torch.equal(rng_state, torch.random.get_rng_state())

    calls = []

    def zero(layer, hidden):
        calls.append((layer, hidden.shape[1]))
        return torch.zeros_like(hidden)

    assert torch.equal(adapter.generate(ids, mask, generation=generation, bridge_hook=zero), baseline)
    assert calls == [(layer, length) for length in (3, 4, 5) for layer in (0, 1)]
    with pytest.raises(ValueError, match="Bridge delta"):
        adapter(ids, mask, bridge_hook=lambda layer, hidden: None)
    assert torch.equal(adapter.generate(ids, mask, generation=generation), baseline)


def test_checkpoint_verifier_rejects_altered_config(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Qwen checkpoint file SHA256 differs"):
        verify_qwen_checkpoint(tmp_path)
