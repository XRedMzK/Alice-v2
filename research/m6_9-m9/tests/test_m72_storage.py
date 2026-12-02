from dataclasses import replace

import pytest
import torch

from alice.memory.m72_storage import EventState, EventStore
from alice.memory.neural import MemoryAccessError, MemoryAuthority, MemoryCompatibilityError
from alice.runtime.session import LocalSession


def fixture(tmp_path):
    auth = MemoryAuthority(LocalSession.create())
    store = EventStore(tmp_path / "memory", auth, "a" * 64)
    a, b = (auth.issue_verified_session(owner) for owner in ("a", "b"))
    return auth, store, a, b


def test_cold_restore_and_conflicting_writers(tmp_path):
    auth, store, a, _ = fixture(tmp_path)
    write = auth.grant(a, a.user_scope, "write")
    read = auth.grant(a, a.user_scope, "read")
    initial = EventState(a.user_scope, None, {})
    tensors = {"values": torch.eye(4)}
    ref = store.save_event(write, initial, tensors, "v1")
    assert store.save_event(write, initial, tensors, "v1") == ref
    with pytest.raises(MemoryCompatibilityError):
        store.save_event(write, initial, {"values": torch.ones(4)}, "v1")
    state, _ = store.load_event(read)
    store.save_event(write, state, {"values": state.tensors["values"] + 1}, "v2")
    with pytest.raises(MemoryCompatibilityError):
        store.save_event(write, initial, tensors, "other")
    cold_auth, cold, a, _ = fixture(tmp_path)
    read = cold_auth.grant(a, a.user_scope)
    publish = cold_auth.grant(a, a.user_scope, "publish")
    with pytest.raises(MemoryCompatibilityError):
        cold.restore_event(publish, "v1", expected_active="v1")
    cold.restore_event(publish, "v1", expected_active="v2")
    restored, loaded_ref = cold.load_event(read)
    assert loaded_ref == ref and torch.equal(restored.tensors["values"], tensors["values"])


def test_acl_abi_and_tamper(tmp_path):
    auth, store, a, b = fixture(tmp_path)
    read, write = (auth.grant(a, a.user_scope, op) for op in ("read", "write"))
    tensors = {"latent": torch.zeros(3)}
    state = EventState(a.user_scope, None, {})
    store.save_event(write, state, tensors, "v1")
    with pytest.raises(MemoryAccessError):
        store.load_event(replace(read, scope=b.user_scope), "v1")
    with pytest.raises(MemoryAccessError):
        store.load_event(write, "v1")
    with pytest.raises(MemoryAccessError):
        store.save_event(auth.grant(b, b.user_scope, "write"), state, tensors, "v1")
    with pytest.raises(MemoryAccessError):
        store.restore_event(auth.grant(a, a.user_scope, "read"), "v1", expected_active="v1")
    with pytest.raises(MemoryCompatibilityError):
        EventStore(store.root, auth, "b"*64).load_event(read, "v1")
    with pytest.raises(MemoryCompatibilityError):
        store.load_event(read, "../v1")
    weight = next(store.root.rglob("weights.safetensors"))
    weight.write_bytes(weight.read_bytes() + b"x")
    with pytest.raises(MemoryCompatibilityError):
        store.load_event(read, "v1")


def test_read_scope_and_layout_match_compatible_runtime(tmp_path):
    auth, store, a, b = fixture(tmp_path)
    layout = {"weights": torch.empty(0, 3), "domains": torch.empty(0, dtype=torch.long)}
    store = EventStore(store.root, auth, store.abi, layout=layout)
    state = EventState(a.user_scope, None, layout)
    with pytest.raises(MemoryAccessError):
        store.authorize_read(auth.grant(b, b.user_scope), state)
    write = auth.grant(a, a.user_scope, "write")
    with pytest.raises(MemoryCompatibilityError):
        store.save_event(write, state, {"weights": torch.empty(2, 2), "domains": torch.arange(2)}, "v1")
    with pytest.raises(MemoryCompatibilityError):
        store.save_event(write, state, {"weights": torch.empty(2, 3), "domains": torch.arange(1)}, "v1")


def test_restart_recovers_interrupted_rollback(tmp_path):
    from scripts.m72_eval import resume_latest

    auth, store, a, _ = fixture(tmp_path)
    write = auth.grant(a, a.user_scope, "write")
    read = auth.grant(a, a.user_scope)
    publish = auth.grant(a, a.user_scope, "publish")
    store.save_event(write, EventState(a.user_scope, None, {}), {"v": torch.zeros(3)}, "v1")
    first, _ = store.load_event(read)
    newest = store.save_event(write, first, {"v": torch.ones(3)}, "v2")
    store.restore_event(publish, "v1", expected_active="v2")
    repairs = resume_latest(store, {"a": a}, {"a": "v2"})
    assert repairs == [{"owner": "a", "previous": "v1", "restored": newest}]
    assert store.load_event(read)[1] == newest
    assert resume_latest(store, {"a": a}, {"a": "v2"}) == []
