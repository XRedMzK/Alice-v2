"""Exercise durable transaction boundaries with vector banks and real process death."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import os
from pathlib import Path
import signal
from threading import Event

import pytest
import torch

from alice.memory.m8_store import LifecycleStore, confirm_observation
from alice.memory.neural import MemoryAccessError, MemoryAuthority, MemoryCapacityError, MemoryCompatibilityError
from alice.runtime.session import LocalSession


def fixture(root, owner="A", *, abi="a" * 64, capacity=32):
    authority = MemoryAuthority(LocalSession.create())
    store = LifecycleStore(root / "store", authority, abi,
                           mem_layout={"w": torch.empty(0, 1)}, fast_layout={"f": torch.empty(0, 2)},
                           fast_capacity=capacity)
    session = authority.issue_verified_session(owner)
    grants = tuple(authority.grant(session, session.user_scope, op) for op in ("read", "write", "publish"))
    return store, grants


def fast(text):
    return {"f": torch.tensor([[float(text), -float(text)]])}


def train(parent, texts):
    return {"w": torch.cat([parent["w"], torch.tensor([[float(t)] for t in texts])])}


def validate(bank, texts):
    return {"passed": bank["w"][:, 0].tolist() == [float(t) for t in texts],
            "checked_rows": len(texts)}


def notice(store, write, key, text):
    return confirm_observation(store.authority, write, event_id=key, observation=text, source_id=key)


def acquire(store, write, key, text):
    return store.acquire(write, notice(store, write, key, text), text, fast)


def test_lifecycle_paths_and_idempotent_branching(tmp_path):
    store, (read, write, publish) = fixture(tmp_path)
    assert store.load(read).version is None
    first = acquire(store, write, "event-1", "4")
    assert first["pending"] == 1 and first["version"] is None
    assert acquire(store, write, "event-1", "4")["idempotent"]
    with pytest.raises(MemoryCompatibilityError):
        acquire(store, write, "event-1", "6")
    first = store.consolidate(write, publish, train, validate)
    assert first["consolidated"] == 1 and first["pending"] == 0 and first["passed"]
    assert not list(store.root.rglob("W_fast/*.safetensors"))
    assert acquire(store, write, "event-1", "4")["idempotent"]
    acquire(store, write, "event-2", "6")
    mem, active = store.load(read, "mem"), store.load(read)
    assert mem.mem["w"].tolist() == [[4.0]] and not len(mem.fast["f"])
    assert active.fast["f"].tolist() == [[6.0, -6.0]]
    second = store.consolidate(write, publish, train, validate)
    store, (read, write, publish) = fixture(tmp_path)
    assert store.load(read).mem["w"].tolist() == [[4.0], [6.0]]
    with pytest.raises(MemoryCompatibilityError):
        store.rollback(publish, first["version"], expected_active=first["version"])
    store.rollback(publish, first["version"], expected_active=second["version"])
    assert store.load(read).mem["w"].tolist() == [[4.0]]
    assert acquire(store, write, "event-2", "6")["idempotent"]
    acquire(store, write, "event-3", "8")
    branch = store.consolidate(write, publish, train, validate)
    assert branch["pending"] == 0 and store.load(read).mem["w"].tolist() == [[4.0], [8.0]]
    store.rollback(publish, second["version"], expected_active=branch["version"])
    assert store.load(read).mem["w"].tolist() == [[4.0], [6.0]]


def test_neural_read_works_with_inaccessible_archive_and_inactive_component(tmp_path):
    store, (read, write, publish) = fixture(tmp_path)
    acquire(store, write, "e", "8")
    archive = next(store.root.rglob("episodes"))
    archive.rename(archive.with_name("quarantine"))
    assert store.load(read, "fast").fast["f"].tolist() == [[8.0, -8.0]]
    with pytest.raises(FileNotFoundError):
        store.consolidate(write, publish, train, validate)
    assert store.status(read)["pending"] == 1
    archive.with_name("quarantine").rename(archive)
    store.consolidate(write, publish, train, validate)
    archive.rename(archive.with_name("quarantine"))
    folder = next(store.root.rglob("W_fast"))
    folder.rename(folder.with_name("hidden-fast"))
    evidence = next(store.root.rglob("evaluation.json"))
    evidence.rename(evidence.with_suffix(".hidden"))
    assert store.recall(read, "blind", lambda mem, fast, q: mem["w"].tolist(), source="mem") == [[8.0]]


def test_confirmation_acl_layout_capacity_tamper(tmp_path):
    store, (read, write, publish) = fixture(tmp_path, capacity=1)
    auth = store.authority
    other = auth.issue_verified_session("B")
    br, bw, bp = (auth.grant(other, other.user_scope, op) for op in ("read", "write", "publish"))
    event = notice(store, write, "e", "4")
    for wrong_event in (replace(event, origin="host"), replace(event, key_id="other")):
        with pytest.raises(MemoryAccessError):
            store.acquire(write, wrong_event, "4", fast)
    with pytest.raises(MemoryAccessError):
        store.acquire(write, event, "5", fast)
    with pytest.raises(MemoryAccessError):
        store.acquire(bw, event, "4", fast)
    with pytest.raises(MemoryAccessError):
        store.acquire(read, event, "4", fast)
    with pytest.raises(MemoryAccessError):
        store.load(replace(br, scope=read.scope))
    with pytest.raises(MemoryAccessError):
        store.load(auth.grant(other, "public", "read"))
    with pytest.raises(MemoryAccessError):
        store.consolidate(write, bp, train, validate)
    with pytest.raises(MemoryAccessError):
        store.rollback(write, "bogus", expected_active=None)
    with pytest.raises(MemoryCompatibilityError):
        store.acquire(write, event, "4", lambda _: {"f": torch.empty(1, 3)})
    with pytest.raises(MemoryCompatibilityError):
        store.acquire(write, event, "4", lambda _: {"f": torch.full((1, 2), torch.nan)})
    store.acquire(write, event, "4", fast)
    with pytest.raises(MemoryCapacityError):
        acquire(store, write, "f", "6")
    acquire(store, bw, "e", "8")
    assert store.load(br).fast["f"].tolist() == [[8.0, -8.0]]
    state = store.load(read)
    with pytest.raises(MemoryAccessError):
        store.authorize_read(br, state)
    with pytest.raises(MemoryAccessError):
        store.authorize_read(br, replace(state, scope=other.user_scope))
    state.fast["f"].zero_()
    with pytest.raises(MemoryAccessError):
        store.authorize_read(read, state)
    alternate, (wrong_abi, _, _) = fixture(tmp_path, abi="b" * 64)
    with pytest.raises(MemoryCompatibilityError):
        alternate.load(wrong_abi)
    ref = store.consolidate(write, publish, train, validate)
    with pytest.raises(MemoryCompatibilityError):
        store.rollback(bp, ref["version"], expected_active=None)
    f = next(store.root.rglob("W_mem/*/weights.safetensors"))
    f.write_bytes(f.read_bytes() + b"!")
    with pytest.raises(MemoryCompatibilityError):
        store.load(read)
    assert store.status(br)["pending"] == 1


def test_rejected_validation_cannot_publish_or_clear_and_prefix_is_checked(tmp_path):
    store, (read, write, publish) = fixture(tmp_path)
    acquire(store, write, "e1", "2")
    acquire(store, write, "e2", "6")
    no = store.consolidate(write, publish, train, lambda *args: {"passed": False})
    assert not no["passed"] and no["pending"] == 2 and no["version"] is None
    assert store.load(read).fast["f"][:, 0].tolist() == [2.0, 6.0]
    v1 = store.consolidate(write, publish, train, validate)["version"]
    acquire(store, write, "e3", "9")

    def broken(parent, texts):
        parent["w"].zero_()
        return train(parent, texts)

    with pytest.raises(MemoryCompatibilityError):
        store.consolidate(write, publish, broken, validate)
    assert store.status(read)["version"] == v1
    assert store.status(read)["pending"] == 1


def _crash(root, stage):
    store, (_, write, publish) = fixture(Path(root))

    def die(name):
        if name == stage:
            os.kill(os.getpid(), signal.SIGKILL)

    store.consolidate(write, publish, train, validate, failpoint=die)


@pytest.mark.parametrize("stage", ["candidate_staged", "validated", "published", "cleaned"])
def test_sigkill_consolidation_restarts_without_loss_or_duplicate(tmp_path, stage):
    store, (_, write, publish) = fixture(tmp_path)
    acquire(store, write, "old", "1")
    v1 = store.consolidate(write, publish, train, validate)["version"]
    acquire(store, write, "new", "5")
    p = get_context("spawn").Process(target=_crash, args=(str(tmp_path), stage))
    p.start()
    p.join(30)
    assert p.exitcode == -signal.SIGKILL
    store, (read, write, publish) = fixture(tmp_path)
    state = store.load(read)
    if stage in ("published", "cleaned"):
        assert state.version != v1 and state.mem["w"].tolist() == [[1.0], [5.0]]
        assert state.fast["f"].numel() == 0
    else:
        assert state.version == v1 and state.mem["w"].tolist() == [[1.0]]
        assert state.fast["f"].tolist() == [[5.0, -5.0]]
    assert acquire(store, write, "new", "5")["idempotent"]
    result = store.consolidate(write, publish, train, validate)
    assert result["pending"] == 0 and result["seen"] == 2
    assert store.load(read).mem["w"].tolist() == [[1.0], [5.0]]
    assert not list(store.root.rglob("W_fast/*.safetensors"))


def test_concurrent_acquisition_and_stale_candidate(tmp_path):
    store, (read, write, publish) = fixture(tmp_path)
    acquire(store, write, "e1", "3")
    ready, resume = Event(), Event()

    def slow(parent, texts):
        ready.set()
        assert resume.wait(10)
        return train(parent, texts)

    with ThreadPoolExecutor(1) as ex:
        job = ex.submit(store.consolidate, write, publish, slow, validate)
        assert ready.wait(10)
        acquire(store, write, "e2", "8")
        assert store.load(read).fast["f"][:, 0].tolist() == [3.0, 8.0]
        resume.set()
        assert job.result()["pending"] == 1
    assert store.load(read).fast["f"][:, 0].tolist() == [8.0]
    ready.clear()
    resume.clear()
    with ThreadPoolExecutor(1) as ex:
        job = ex.submit(store.consolidate, write, publish, slow, validate)
        assert ready.wait(10)
        store.consolidate(write, publish, train, validate)
        resume.set()
        with pytest.raises(MemoryCompatibilityError):
            job.result()
    assert store.load(read).mem["w"][:, 0].tolist() == [3.0, 8.0]
