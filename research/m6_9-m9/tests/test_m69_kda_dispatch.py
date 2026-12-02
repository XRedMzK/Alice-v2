"""Explicit CUDA regressions for the M6.9 full-prefix chunk route."""
from pathlib import Path
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fla")

from alice.native.config import NativeConfig
from alice.native.model import AliceNativeCore
from fla.layers import kda
from training.m652_diagnostics_v1 import comparison
from training.m68_inference import full_prefix

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/evidence/m6_5/ddn_plan_v3/numerical_preregistration_v1.json"


def test_full_prefix_overrides_installed_fla_boundary_without_mutating_checkpoint(monkeypatch):
    # The real FLA layer runs its dispatch/projection code. Replacing the raw
    # kernels permits checking dispatch on CPU even when CUDA is hidden.
    calls = []

    def chunk(q, **_):
        calls.append(("chunk", q.shape[1]))
        return q, None

    def recurrent(q, **_):
        calls.append(("fused_recurrent", q.shape[1]))
        return q, None

    monkeypatch.setattr(kda, "chunk_kda", chunk)
    monkeypatch.setattr(kda, "fused_recurrent_kda", recurrent)

    class Gate(torch.nn.Module):
        def forward(self, value, gate):
            return value

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(layer_types=("kda",))
            self.layer = kda.KimiDeltaAttention(hidden_size=32, num_heads=2, head_dim=16,
                                                use_short_conv=False, layer_idx=0)
            self.layer.o_norm = Gate()
            self.layers = (SimpleNamespace(mixer=SimpleNamespace(layer=self.layer)),)
            self.bridge_reader = None

        def forward(self, ids, *, logits_to_keep):
            hidden = torch.zeros(*ids.shape, 32)
            return self.layer(hidden, use_cache=False)[0]

    core = Core().eval()
    before = {key: value.detach().clone() for key, value in core.state_dict().items()}
    for length in (63, 64, 65, 66):
        ids = torch.empty(2, length, dtype=torch.long)
        with torch.no_grad():
            core(ids, logits_to_keep=0)
        full_prefix(core, torch.empty(2, length, dtype=torch.long))
        assert core.layer.training is False and core.layer.mode == "chunk"
    assert set(before) == set(core.state_dict())
    assert all(torch.equal(value, core.state_dict()[key]) for key, value in before.items())
    assert calls == [
        ("fused_recurrent", 63), ("chunk", 63),
        ("fused_recurrent", 64), ("chunk", 64),
        ("chunk", 65), ("chunk", 65),
        ("chunk", 66), ("chunk", 66),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA KDA numerical regression")
def test_chunk_boundary_causality_batch_isolation_and_gradient():
    protocol = json.loads(PROTOCOL.read_text())
    torch.manual_seed(6505)
    config = NativeConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                          num_hidden_layers=2, layer_types=("kda", "gqa"), num_attention_heads=2,
                          num_key_value_heads=1, head_dim=64, bridge_layers=(),
                          max_position_embeddings=128, backend="fla")
    model = AliceNativeCore(config).cuda().eval()
    ids = torch.randint(7, 128, (2, 66), generator=torch.Generator(device="cuda").manual_seed(6505), device="cuda")
    full = full_prefix(model, ids)
    for length in (63, 64, 65):
        short = full_prefix(model, ids[:, :length])
        assert comparison(short, full[:, :length], protocol)["passed"]
    changed = ids.clone()
    changed[0, 64:] = 7 + ((changed[0, 64:] - 7 + 17) % (128 - 7))
    new = full_prefix(model, changed)
    assert torch.equal(new[0, :64], full[0, :64])
    assert torch.equal(new[1], full[1])
    assert not torch.equal(new[0, 64:], full[0, 64:])
    train_input = ids[:, :65]
    expected = full_prefix(model, train_input)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        train = model.train()(train_input)
        loss = train.float().square().mean()
    assert comparison(train, expected, protocol)["passed"]
    loss.backward()
    gradient = model.layers[0].mixer.layer.f_proj[0].weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().max() > 0
