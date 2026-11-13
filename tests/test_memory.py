"""Invented unit vectors and random hidden states exercise the host boundary."""
from dataclasses import replace
import hashlib

import pytest
import torch
from torch.nn import functional as F

from alice.bridge import BridgeConfig, GatedMemoryBridge
from alice.memory import (AssociativeBank, BankBinding, FastMemory, MemoryABI,
                          MemoryAccessError, MemoryAuthority, MemoryCapacityError,
                          MemoryCompatibilityError, MemoryStore, NeuralMemoryReader)
from alice.runtime import LocalSession


def authority():
    return MemoryAuthority(LocalSession.create())


def abi(bridge):
    def digest(label):
        return hashlib.sha256(label.encode()).hexdigest()
    return MemoryABI(digest("unit architecture"), digest("unit model parameters"),
                     digest("unit token mapping"), bridge.semantic.fingerprint(), dim=8)


def small_bridge():
    return GatedMemoryBridge(BridgeConfig(core_dim=16, memory_dim=8, num_heads=2, head_dim=4))


def event(auth, write, name, key_id="entry-a"):
    return auth.confirm_event(write, event_id=name, key_id=key_id, source_id="fresh-unit-fixture")


def test_fast_updates_require_confirmed_owner_and_preserve_existing_on_capacity():
    auth = authority()
    first = auth.issue_verified_session("unit-owner-a")
    second = auth.issue_verified_session("unit-owner-b")
    write = auth.grant(first, first.user_scope, "write")
    bank = FastMemory(1, 8, authority=auth, scope=first.user_scope, max_update_norm=.25)
    key, value = torch.eye(8)[0], torch.eye(8)[1]
    with pytest.raises(MemoryAccessError):
        auth.grant(second, first.user_scope, "read")
    with pytest.raises(MemoryAccessError):
        bank.update(event(auth, auth.grant(second, second.user_scope, "write"), "foreign"), key, value)
    confirmed = event(auth, write, "write-a")
    result = bank.update(confirmed, key, value)
    assert result["delta_norm"] <= .25
    assert bank.update(confirmed, key, value)["idempotent"]
    with pytest.raises(MemoryAccessError, match="reused"):
        bank.update(confirmed, key, -value)
    before = bank.values.clone()
    with pytest.raises(MemoryCapacityError):
        bank.update(event(auth, write, "write-b", "entry-b"), torch.eye(8)[2], -value)
    assert torch.equal(bank.values, before)
    bank.update(event(auth, write, "update-a"), key, -value)
    assert bank.version == 2 and len(bank.key_ids) == 1


def test_shared_bank_writes_need_host_operator():
    auth = authority()
    with pytest.raises(MemoryAccessError, match="operator"):
        auth.grant(auth.local_session, "public", "write")
    assert auth.grant(auth.operator_session(), "agent", "write").scope == "agent"


def test_store_restart_abi_integrity_and_immutable_version(tmp_path):
    bridge = small_bridge()
    first = authority()
    identity = first.local_session
    write = first.grant(identity, identity.user_scope, "write")
    bank = FastMemory(2, 8, authority=first, scope=identity.user_scope)
    key, value = torch.eye(8)[0], torch.eye(8)[1]
    bank.update(event(first, write, "persist-one"), key, value)
    store = MemoryStore(tmp_path / "vault", first)
    compatible = abi(bridge)
    metadata = store.save(write, bank, compatible, "unit-v1")
    with pytest.raises(MemoryCompatibilityError, match="already exists"):
        store.save(write, bank, compatible, "unit-v1")
    published = first.grant(identity, identity.user_scope, "publish")
    store.publish(published, "W_fast", "unit-v1", expected_weights_sha256=metadata["weights_sha256"],
                  evaluation={"passed": True, "weights_sha256": metadata["weights_sha256"],
                              "evidence_sha256": hashlib.sha256(b"fresh test receipt").hexdigest()})
    second = authority()  # Same OS owner, fresh authority/session, same private store key.
    restored_store = MemoryStore(tmp_path / "vault", second)
    read = second.grant(second.local_session, second.local_session.user_scope, "read")
    restored, actual_metadata = restored_store.load(read, "W_fast", compatible)
    assert actual_metadata["version"] == "unit-v1"
    assert torch.equal(restored(key[None, None]), bank(key[None, None]))
    assert restored.version == bank.version and restored.key_ids == bank.key_ids
    with pytest.raises(MemoryCompatibilityError, match="ABI"):
        restored_store.load(read, "W_fast", replace(compatible, core_weights_sha256=hashlib.sha256(b"different").hexdigest()))
    with pytest.raises(MemoryAccessError):
        restored_store.load(replace(read, scope="public"), "W_fast", compatible)
    weights = next((tmp_path / "vault").rglob("weights.pt"))
    weights.write_bytes(weights.read_bytes() + b"changed")
    with pytest.raises(MemoryCompatibilityError, match="checksum"):
        restored_store.load(read, "W_fast", compatible, "unit-v1")


def test_reader_changes_hidden_from_neural_value_and_pins_full_decode():
    auth, bridge = authority(), small_bridge()
    hidden = torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(772))
    query = F.normalize(bridge.semantic.encode_key(hidden[:, 2:3]).detach(), dim=-1)[0, 0]
    session = auth.local_session
    write = auth.grant(session, session.user_scope, "write")
    read = auth.grant(session, session.user_scope, "read")
    bank = FastMemory(2, 8, authority=auth, scope=session.user_scope)
    bank.update(event(auth, write, "one"), query, torch.eye(8)[1])
    reader = NeuralMemoryReader(bridge, auth, [BankBinding(session.user_scope, read, fast=bank)], mode="fast")
    reader.begin([3])
    first = reader(4, hidden)
    assert torch.equal(first[:, :2], torch.zeros_like(first[:, :2]))
    assert float(first[:, 2:].detach().norm()) > 0
    second = reader(10, hidden)
    assert second.shape == hidden.shape and reader.stats["canonical_query_count"] == 1
    bank.update(event(auth, write, "two"), query, -torch.eye(8)[1])
    with pytest.raises(MemoryCompatibilityError, match="changed during"):
        reader(4, hidden)
    reader.begin([3])
    altered = reader(4, hidden)
    assert not torch.equal(first, altered)
    # Unknown queries yield exactly zero, so no invented value reaches Core.
    absent = NeuralMemoryReader(bridge, auth, [BankBinding(session.user_scope, read, fast=bank)],
                               confidence_threshold=1.0)
    absent.begin([1])
    assert torch.equal(absent(4, hidden), torch.zeros_like(hidden))


def test_authorize_all_scopes_before_touching_any_bank():
    auth, bridge = authority(), small_bridge()
    session = auth.local_session
    read = auth.grant(session, session.user_scope, "read")
    invalid = replace(read, scope="public")
    class UntouchableBank:
        def __getattribute__(self, name):
            raise AssertionError("Unauthorized bank was touched")
    with pytest.raises(MemoryAccessError):
        NeuralMemoryReader(bridge, auth, [BankBinding(session.user_scope, read, mem=UntouchableBank()),
                                         BankBinding("public", invalid)])


def test_bridge_has_frozen_semantics_and_position_local_gradients():
    bridge = small_bridge()
    hidden = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(733))
    slots = torch.randn(2, 4, 2, 8, generator=torch.Generator().manual_seed(734), requires_grad=True)
    delta = bridge(4, hidden, slots)
    delta[:, 1].square().sum().backward()
    assert slots.grad[:, 1].abs().sum() > 0
    assert torch.equal(slots.grad[:, 0], torch.zeros_like(slots.grad[:, 0]))
    assert torch.equal(slots.grad[:, 2:], torch.zeros_like(slots.grad[:, 2:]))
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in bridge.semantic.parameters())
    assert bridge.parameter_counts()["W_bridge"] == bridge.config.parameter_count()
    assert torch.equal(bridge(4, hidden, slots.detach()[:, :, :0]), torch.zeros_like(hidden))


def test_associative_bank_is_independently_trainable():
    bank = AssociativeBank(2, 8)
    bank.activate(2)
    with torch.no_grad():
        bank.values.copy_(torch.eye(8)[:2])
    query = bank.keys[None, :1].detach().clone()
    output = bank(query)
    assert output.shape == query.shape and torch.isfinite(output).all()
    output.square().sum().backward()
    assert bank.keys.grad is not None and bank.values.grad is not None
