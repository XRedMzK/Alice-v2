"""CPU checks on fresh, artificial token tensors; no learned assets required."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from alice.native import AliceNativeCore, NativeConfig
from alice.native.generation import generate
from alice.native.reference import naive_attnres, naive_recurrent_kda


def tiny_config(**overrides):
    config = NativeConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=4, num_attention_heads=2,
                          num_key_value_heads=1, head_dim=16, backend="reference",
                          max_position_embeddings=64, block_size=4, bridge_layers=(1, 3))
    return replace(config, **overrides)


@pytest.fixture
def core():
    torch.manual_seed(19)
    return AliceNativeCore(tiny_config())


def test_full_default_parameter_count_on_meta_device():
    with torch.device("meta"):
        model = AliceNativeCore(NativeConfig(backend="reference"))
    assert model.parameter_counts()["W_core"] == 137_942_672
    assert all(parameter.device.type == "meta" for parameter in model.parameters())


def test_default_architecture_and_config_roundtrip():
    config = NativeConfig()
    assert config.parameter_count() == 137_942_672
    assert config.layer_types.count("kda") == 12
    assert config.layer_types.count("gqa") == 4
    assert config.bridge_layers == (4, 10)
    assert NativeConfig.from_dict(config.to_dict()) == config
    assert NativeConfig.from_dict(config.to_dict()).architecture_hash() == config.architecture_hash()
    with pytest.raises(ValueError):
        NativeConfig.from_dict({"unsupported_field": 1})
    with pytest.raises(ValueError):
        replace(config, num_key_value_heads=5)


@pytest.mark.parametrize("tied,convolution", [(True, True), (False, False)])
def test_parameter_formula_and_alias(tied, convolution):
    config = tiny_config(tie_word_embeddings=tied, use_short_conv=convolution)
    model = AliceNativeCore(config)
    assert model.parameter_counts()["W_core"] == config.parameter_count()
    assert (model.embed_tokens.weight is model.lm_head.weight) == tied
    assert model.tensor_manifest()["embed_tokens.weight"]["shape"] == [64, 32]


def test_forward_backward_and_no_cross_call_state(core):
    tokens = torch.arange(18).reshape(2, 9) % 64
    logits = core(tokens)
    assert logits.shape == (2, 9, 64)
    assert torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), tokens.roll(-1, 1).reshape(-1))
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in core.parameters())
    with torch.no_grad():
        torch.testing.assert_close(core(tokens), logits.detach(), rtol=0, atol=0)
    assert core.execution_backends() == ["reference", "reference", "reference", "pytorch_sdpa"]


def test_causality_prefix_and_batch_isolation(core):
    core.eval()
    tokens = torch.arange(24).reshape(2, 12) % 64
    changed = tokens.clone()
    changed[0, 7:] = (changed[0, 7:] + 17) % 64
    with torch.no_grad():
        baseline, modified = core(tokens), core(changed)
        torch.testing.assert_close(baseline[0, :7], modified[0, :7], rtol=0, atol=0)
        torch.testing.assert_close(baseline[1], modified[1], rtol=0, atol=0)
        torch.testing.assert_close(core(tokens[:, :7]), baseline[:, :7], rtol=2e-5, atol=2e-6)
        assert not torch.allclose(baseline[0, 7:], modified[0, 7:])


def test_external_reader_zero_effect_and_nonzero_effect(core):
    tokens = torch.arange(10).reshape(1, 10)
    with torch.no_grad():
        baseline = core(tokens)
        calls = []
        def zero(index, hidden):
            calls.append(index)
            return torch.zeros_like(hidden)
        core.set_bridge_reader(zero)
        torch.testing.assert_close(core(tokens), baseline, rtol=0, atol=0)
        assert calls == [1, 3]
        delta = torch.linspace(-0.1, 0.1, 32)
        core.set_bridge_reader(lambda index, hidden: delta.to(hidden).expand_as(hidden))
        assert not torch.allclose(core(tokens), baseline)
        assert core.parameter_counts()["W_bridge"] == 0
        core.set_bridge_reader(None)
        torch.testing.assert_close(core(tokens), baseline, rtol=0, atol=0)


@pytest.mark.parametrize("bad_delta", [lambda h: h[..., :-1],
                                         lambda h: h.double(),
                                         lambda h: torch.full_like(h, float("nan"))])
def test_reader_rejects_invalid_delta(core, bad_delta):
    core.set_bridge_reader(lambda index, hidden: bad_delta(hidden))
    with pytest.raises(ValueError, match="Memory Reader"):
        core(torch.tensor([[1, 8, 9]]))


def test_reference_depth_mixture_and_kda_resume():
    torch.manual_seed(3)
    sources = [torch.randn(2, 5, 8) for _ in range(3)]
    output, weights = naive_attnres(torch.zeros(8), sources, torch.ones(8), return_weights=True)
    torch.testing.assert_close(output, torch.stack(sources).mean(0))
    torch.testing.assert_close(weights, torch.full((3, 2, 5), 1 / 3))
    q, k, v = (torch.randn(2, 9, 2, 4) * 0.1 for _ in range(3))
    decay = -torch.rand_like(q)
    beta = torch.rand(2, 9, 2)
    complete, state = naive_recurrent_kda(q, k, v, decay, beta, output_final_state=True)
    first, saved = naive_recurrent_kda(q[:, :4], k[:, :4], v[:, :4], decay[:, :4], beta[:, :4],
                                      output_final_state=True)
    rest, resumed = naive_recurrent_kda(q[:, 4:], k[:, 4:], v[:, 4:], decay[:, 4:], beta[:, 4:],
                                        initial_state=saved, output_final_state=True)
    torch.testing.assert_close(torch.cat((first, rest), 1), complete, rtol=0, atol=0)
    torch.testing.assert_close(resumed, state, rtol=0, atol=0)


class FixedLogits(nn.Module):
    """An artificial terminal-token control, not a trained language model."""
    config = SimpleNamespace(vocab_size=10, max_position_embeddings=32)

    def __init__(self, token):
        super().__init__()
        self.token = token

    def forward(self, tokens, *, logits_to_keep):
        logits = torch.zeros((1, 1, 10), device=tokens.device)
        logits[0, 0, self.token] = 10
        return logits


@pytest.mark.parametrize("token,reason", [(2, "eos"), (6, "stop"), (8, "max_new_tokens")])
def test_generation_terminal_controls(token, reason):
    model = FixedLogits(token)
    model.train()
    result = generate(model, torch.tensor([[1, 7]]), 3, valid_token_ids=range(10))
    assert result.stop_reason == reason
    assert result.token_ids == [token] * (3 if reason == "max_new_tokens" else 1)
    assert model.training


def test_generation_is_seeded_bounded_and_cancellable(core):
    arguments = dict(max_new_tokens=3, valid_token_ids=range(7, 64), temperature=0.8,
                     seed=21, eos_token_ids=(), stop_token_ids=())
    first = generate(core, torch.tensor([[1, 8, 11]]), **arguments)
    second = generate(core, torch.tensor([[1, 8, 11]]), **arguments)
    assert first.token_ids == second.token_ids
    assert len(first.token_ids) == 3
    result = generate(core, torch.tensor([[1, 8]]), 3, valid_token_ids=range(64), cancelled=lambda: True)
    assert result.token_ids == [] and result.stop_reason == "cancelled"
    with pytest.raises(ValueError, match="window"):
        generate(core, torch.ones(1, 63, dtype=torch.long), 2, valid_token_ids=range(64))
