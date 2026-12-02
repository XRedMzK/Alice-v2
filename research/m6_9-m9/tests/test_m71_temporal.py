import pytest
import torch

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig
from alice.memory.qwen import QwenMemoryABI
from alice.memory.neural import AssociativeBank, MemoryAccessError, MemoryAuthority, MemoryCompatibilityError, MemoryStore
from alice.memory.temporal import (CAPACITY, INTENT_ID, TemporalBridge, TemporalHook, TemporalMemoryABI,
                                   open_temporal_bank)
from alice.runtime.session import LocalSession
from scripts.m71_run import plan
from training.m71_data import load_protocol, sequences


def test_temporal_layout_composes_multiple_records_only_for_t1():
    bridge = TemporalBridge(BridgeConfig(core_dim=16, memory_dim=8, num_heads=2, head_dim=4,
                                         insertion_layers=(9, 18))).requires_grad_(False)
    active = torch.ones((5, CAPACITY), dtype=torch.bool)
    active[0, 2] = False
    intents = torch.tensor([INTENT_ID[k] for k in ("current", "history", "timeline", "history_all", "other")])
    assert bridge.select(intents, active, "T0").tolist() == [
        [1, -1, -1], [1, -1, -1], [7, -1, -1], [8, -1, -1], [-1, -1, -1],
    ]
    assert bridge.select(intents, active, "T1").tolist() == [
        [1, -1, -1], [1, -1, -1], [0, 1, 2], [0, 1, -1], [-1, -1, -1],
    ]
    base = QwenMemoryABI("a"*64, "b"*64, "c"*64, bridge.semantic.fingerprint(),
                         "d"*64, bridge_tensor_hash(bridge), 8)
    assert TemporalMemoryABI(base, "T0").manifest() != TemporalMemoryABI(base, "T1").manifest()


def test_temporal_delta_routes_query_before_insertion_and_backpropagates_to_values():
    bridge = TemporalBridge(BridgeConfig(core_dim=16, memory_dim=8, num_heads=2, head_dim=4,
                                         insertion_layers=(9, 18), gate_init=0.1)).requires_grad_(False)
    with torch.no_grad():
        last = bridge.route_projection[-1]
        last.weight.zero_()
        last.bias.zero_()
        last.bias[INTENT_ID["timeline"]] = 1
    values = torch.randn(1, CAPACITY, 8, requires_grad=True)
    active = torch.tensor([[True, True, True, False, False, False, False, False, False]])
    anchor = torch.tensor([[False, True, True, False, False]])
    hook = TemporalHook(bridge, "T1", values, active, torch.tensor([5]), anchor)
    hidden = torch.randn(1, 7, 16)
    delta = hook(9, hidden) + hook(18, hidden)
    assert torch.count_nonzero(delta[:, :4]) == 0
    assert hook.selected.tolist() == [[0, 1, 2]]
    delta.square().sum().backward()
    assert (values.grad[0, :3].norm(dim=-1) > 0).all()
    assert torch.count_nonzero(values.grad[0, 3:]) == 0
    assert all(p.grad is None for p in bridge.parameters())


def test_temporal_cold_requests_have_no_cases_or_routing_labels():
    protocol = load_protocol()
    for seed in protocol["bridge_seeds"]:
        owner_sequences = sequences(protocol, seed=seed)
        panels, scoring = plan(owner_sequences)
        ids = {item["id"] for panel in panels.values() for item in panel["requests"]}
        assert set(scoring) <= ids
        for panel in panels.values():
            for item in panel["requests"]:
                assert not set(item) & {"answer", "expected", "intent", "slots", "value"}
                for timeline in owner_sequences:
                    assert all(record.event_text not in item["prompt"] for record in timeline.preferences)


def test_mode_and_owner_checks_persist_across_temporal_load(tmp_path):
    bridge = TemporalBridge(BridgeConfig(core_dim=16, memory_dim=8, num_heads=2, head_dim=4,
                                         insertion_layers=(9, 18))).requires_grad_(False)
    base = QwenMemoryABI("a"*64, "b"*64, "c"*64, bridge.semantic.fingerprint(),
                         "d"*64, bridge_tensor_hash(bridge), 8)
    abi = TemporalMemoryABI(base, "T1")
    authority = MemoryAuthority(LocalSession.create())
    owner = authority.issue_verified_session("alice-owner")
    foreign = authority.issue_verified_session("alice-foreign")
    store = MemoryStore(tmp_path / "memory", authority)
    bank = AssociativeBank(CAPACITY, 8, scope=owner.user_scope)
    bank.activate(2)
    store.save(authority.grant(owner, owner.user_scope, "write"), bank, abi, "v2")
    loaded, meta = open_temporal_bank(store, bridge, owner, abi, "v2", device="cpu")
    assert meta["scope"] == owner.user_scope
    assert torch.equal(loaded.active, bank.active)
    with pytest.raises(MemoryCompatibilityError):
        open_temporal_bank(store, bridge, owner, TemporalMemoryABI(base, "T0"), "v2", device="cpu")
    with pytest.raises(MemoryAccessError):
        authority.grant(foreign, owner.user_scope, "read")
