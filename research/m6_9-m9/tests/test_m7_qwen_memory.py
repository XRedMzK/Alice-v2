from dataclasses import replace

import pytest
import torch

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig, GatedMemoryBridge
from alice.memory.neural import (AssociativeBank, MemoryAccessError, MemoryAuthority,
                                 MemoryCompatibilityError, MemoryStore)
from alice.memory.qwen import QwenMemoryABI, QwenMemoryReader, project_query, trusted_swap_readers
from alice.runtime.session import LocalSession


@pytest.fixture
def components():
    authority = MemoryAuthority(LocalSession.create())
    owner_a = authority.issue_verified_session("alice-m7-a")
    owner_b = authority.issue_verified_session("alice-m7-b")
    bridge = GatedMemoryBridge(BridgeConfig(core_dim=16, memory_dim=8, num_heads=2,
                                           head_dim=4, insertion_layers=(9, 18), gate_init=.05))
    bridge.requires_grad_(False)
    abi = QwenMemoryABI("a" * 64, "b" * 64, "c" * 64, bridge.semantic.fingerprint(),
                        "d" * 64, bridge_tensor_hash(bridge), dim=8)
    return authority, owner_a, owner_b, bridge, abi


def test_qwen_temporal_query_path_pins_prefix_and_backpropagates_only_to_memory(components):
    authority, owner, _, bridge, _ = components
    memory = AssociativeBank(4, 8, scope=owner.user_scope)
    with torch.no_grad():
        memory.activate(2)
        memory.values[:2].copy_(torch.eye(8)[:2])
    reader = QwenMemoryReader(bridge, authority, owner, memory)
    hidden = torch.randn((1, 7, 16), generator=torch.Generator().manual_seed(2))
    anchor = torch.tensor([[False, True, True, False, False]])
    reference = project_query(bridge, hidden[:, :5], [5], anchor)
    reader.begin([5], anchor_mask=anchor)
    delta = reader(9, hidden)
    assert torch.count_nonzero(delta[:, :4]) == 0
    new_hidden = hidden.clone()
    new_hidden[:, 1:3] += 50
    delta = delta + reader(18, new_hidden)
    torch.testing.assert_close(reader._query, reference, atol=0, rtol=0)
    delta.square().sum().backward()
    assert memory.keys.grad is not None and torch.count_nonzero(memory.keys.grad) > 0
    assert memory.values.grad is not None and torch.count_nonzero(memory.values.grad) > 0
    assert all(parameter.grad is None for parameter in bridge.parameters())
    with torch.no_grad():
        memory.values.add_(1)
    with pytest.raises(MemoryCompatibilityError):
        reader(18, hidden)
    with pytest.raises(MemoryCompatibilityError):
        reader.begin([2], anchor_mask=anchor)


def test_qwen_empty_memory_produces_zero_delta(components):
    authority, owner, _, bridge, _ = components
    memory = AssociativeBank(4, 8, scope=owner.user_scope)
    reader = QwenMemoryReader(bridge, authority, owner, memory)
    hidden = torch.randn(1, 5, 16)
    reader.begin([3])
    assert torch.equal(reader(9, hidden), torch.zeros_like(hidden))
    assert torch.equal(reader(18, hidden), torch.zeros_like(hidden))


def test_qwen_immutable_versions_reopen_with_real_grants_and_swap_without_relabeling(components, tmp_path):
    authority, owner_a, owner_b, bridge, abi = components
    store = MemoryStore(tmp_path / "memory", authority)
    assert QwenMemoryABI.from_manifest(abi.manifest()) == abi
    for index, (owner, version) in enumerate(((owner_a, "a-v1"), (owner_b, "b-v1"))):
        bank = AssociativeBank(4, 8, scope=owner.user_scope)
        with torch.no_grad():
            bank.activate(1)
            bank.values[0, index] = 1
        store.save(authority.grant(owner, owner.user_scope, "write"), bank, abi, version)

    fresh = MemoryAuthority(LocalSession.create())
    reopened = MemoryStore(store.root, fresh)
    a = fresh.issue_verified_session(owner_a.principal_id)
    b = fresh.issue_verified_session(owner_b.principal_id)
    swapped_a, swapped_b = trusted_swap_readers(bridge, reopened, abi, (a, "a-v1"), (b, "b-v1"), device="cpu")
    assert swapped_a.reference["scope"] == b.user_scope
    assert swapped_b.reference["scope"] == a.user_scope
    assert swapped_a.bank.values[0, 1] == swapped_b.bank.values[0, 0] == 1
    with pytest.raises(MemoryAccessError):
        fresh.grant(a, b.user_scope, "read")
    with pytest.raises(MemoryAccessError):
        QwenMemoryReader(bridge, fresh, a, swapped_a.bank, abi=abi, reference=swapped_a.reference)
    with pytest.raises(MemoryCompatibilityError):
        QwenMemoryReader.load(bridge, reopened, a, replace(abi, tokenizer_hash="e" * 64), "a-v1", device="cpu")
    with torch.no_grad():
        bridge.sites["9"].gate.add_(.01)
    with pytest.raises(MemoryCompatibilityError):
        QwenMemoryReader.load(bridge, reopened, a, abi, "a-v1", device="cpu")
    with pytest.raises(MemoryCompatibilityError):
        swapped_a.begin([3])
