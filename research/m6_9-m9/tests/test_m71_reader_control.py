import torch

from alice.bridge.neural import BridgeConfig
from alice.memory.neural import AssociativeBank
from alice.memory.temporal import CAPACITY, INTENT_ID, TemporalBridge, TemporalHook
from scripts.m71_reader_control import R0Hook, copied_bank


def test_single_active_r0_slot_has_exact_r1_bridge_padding_and_mask():
    config = BridgeConfig(core_dim=12, memory_dim=6, num_heads=2, head_dim=4, insertion_layers=(9, 18))
    bridge = TemporalBridge(config).eval().requires_grad_(False)
    original = AssociativeBank(CAPACITY, config.memory_dim, scope="user/test")
    with torch.no_grad():
        original.active[3] = True
        original.values[3].copy_(torch.arange(config.memory_dim) / 5)
    keys = torch.randn_like(original.keys)
    bank = copied_bank(original, keys)
    hidden = torch.randn(1, 7, config.core_dim)
    lengths = torch.tensor([5])
    anchor = torch.tensor([[False, True, True, False, False]])
    r0 = R0Hook(bridge, bank, lengths, anchor)
    r1 = TemporalHook(bridge, "T0", original.values[None], original.active[None], lengths, anchor,
                      development_intents=torch.tensor([INTENT_ID["name"]]))

    for layer in config.insertion_layers:
        delta = r0(layer, hidden)
        assert torch.equal(delta, r1(layer, hidden))
        assert not torch.count_nonzero(delta[:, :4, :])
    assert r0.trace()["top_slot"] == 3
    assert r0.trace()["weights"][3] == 1
    assert torch.equal(bank.values, original.values)
    assert torch.equal(bank.active, original.active)
    assert torch.equal(bank.keys, keys)
    assert not torch.equal(original.keys, keys)
