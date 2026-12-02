"""Kill a real executive process at boundaries spanning the M9 journal and M8 signed head."""
from multiprocessing import get_context
import json
import os
import signal
import sqlite3
import time
from types import SimpleNamespace

import pytest

from alice.memory.neural import MemoryAccessError, MemoryAuthority, MemoryCompatibilityError
from alice.runtime.m9_executive import DeferredTurn, Executive, Policy
from alice.runtime.m9_neural import NeuralBackend
from alice.runtime.m9_acquisition import classify_utterance
from alice.runtime.session import LocalSession
from test_m9_neural import QUESTION, TinyRuntime


_NOTICE = "Ты любишь торты"
_EVENT = "delivery-12"
_POLICY = Policy(idle_seconds=0.05, sleep_seconds=0.05, retry_seconds=0.05, context_turns=0)


def backend_for(root):
    backend = NeuralBackend(root / "weights", runtime=TinyRuntime())
    backend._assessor = SimpleNamespace(classify=classify_utterance)
    return backend


def kill_executive(root, boundary):
    backend = backend_for(root)

    def kill(*_args, **_kwargs):
        os.kill(os.getpid(), signal.SIGKILL)

    if boundary == "after_prepare":
        backend.acquire = kill
    elif boundary == "after_fast":
        backend.generate = kill
    elif boundary == "after_publish":
        original = backend.store._clean

        def clean(owner, head):
            if head["cleanup"]:
                kill()
            original(owner, head)

        backend.store._clean = clean

    with Executive(root, backend, _POLICY) as executive:
        executive.chat(_NOTICE, _EVENT)
        # Only the background scheduler may open the publication transaction.
        with executive.condition:
            executive.condition.wait_for(lambda: executive.closed, timeout=15)
        raise AssertionError("Expected process interruption was not reached")


@pytest.mark.parametrize("boundary", ["after_prepare", "after_fast", "after_publish"])
def test_sigkill_and_cold_replay_across_executor_and_memory_store(tmp_path, boundary):
    proc = get_context("spawn").Process(target=kill_executive, args=(tmp_path, boundary))
    proc.start()
    try:
        proc.join(30)
        assert proc.exitcode == -signal.SIGKILL
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(5)

    assert len(list(tmp_path.rglob("W_fast/*.safetensors"))) == int(boundary != "after_prepare")
    cold = backend_for(tmp_path)
    def classify_after_restart(text):
        if text == _NOTICE:
            pytest.fail("A committed write reached the changed acquisition model on recovery")
        return classify_utterance(text)
    cold._assessor = SimpleNamespace(classify=classify_after_restart)
    before = cold.status()
    assert before["seen"] == int(boundary != "after_prepare")
    assert before["pending"] == int(boundary == "after_fast")
    if boundary == "after_publish":
        assert before["version"] and not list(tmp_path.rglob("W_fast/*.safetensors"))
    with Executive(tmp_path, cold, _POLICY) as executive:
        original = executive.chat(_NOTICE, _EVENT)
        assert original["acquired"] and original == executive.chat(_NOTICE, _EVENT)
        with pytest.raises(MemoryCompatibilityError):
            executive.chat("Ты любишь пироги", _EVENT)
        deadline = time.monotonic() + 10
        while executive.status()["pending"] and time.monotonic() < deadline:
            time.sleep(0.02)
        state = executive.status()
        assert state["pending"] == state["inbox"] == 0 and state["seen"] == 1
        assert state["archived"] == 1 and state["version"]
        assert executive.chat(QUESTION)["text"] == "торты"
        assert not list(tmp_path.rglob("W_fast/*.safetensors"))


def test_no_write_survives_generation_failure_and_changed_assessor(tmp_path):
    source = "Ты любишь пироги?"
    first = backend_for(tmp_path)
    def failed_generation(*args, **kwargs):
        raise RuntimeError("generation unavailable")
    first.generate = failed_generation
    with Executive(tmp_path, first, Policy(idle_seconds=60)) as before:
        with pytest.raises(RuntimeError, match="generation unavailable"):
            before.chat(source, "question")
        assert before.status()["inbox"] == 1

    cold = backend_for(tmp_path)
    cold._assessor = SimpleNamespace(classify=lambda text: classify_utterance("Ты любишь пироги"))
    with Executive(tmp_path, cold, Policy(idle_seconds=60)) as after:
        reply = after.chat(source, "question")
        assert not reply["acquired"] and reply["decision"] == "no_observation"
        assert after.status()["seen"] == 0 and after.status()["inbox"] == 0


def test_legacy_pending_signed_event_rejects_a_different_source(tmp_path):
    backend = backend_for(tmp_path)
    backend.acquire(_EVENT, _NOTICE, "different-source")
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as executive:
        with pytest.raises(MemoryCompatibilityError, match="delivered turn"):
            executive.chat(_NOTICE, _EVENT)
        assert executive.status()["seen"] == 1 and executive.status()["inbox"] == 1


@pytest.mark.parametrize("pending", [False, True])
def test_changed_source_is_neither_admitted_nor_acknowledged_by_archive(tmp_path, pending):
    with Executive(tmp_path, backend_for(tmp_path), Policy(idle_seconds=60)) as executive:
        if pending:
            executive.journal.enqueue(_EVENT, _NOTICE, 32, 32)
        else:
            assert executive.chat(_NOTICE, _EVENT)["acquired"]
        with sqlite3.connect(executive.journal.live) as db:
            db.execute("UPDATE turns SET body=? WHERE id=?", ("Ты любишь пироги", _EVENT))
        with pytest.raises(MemoryCompatibilityError, match="source differs"):
            if pending:
                executive.chat(_NOTICE, _EVENT)
            else:
                executive.journal.prune(0)
        state = executive.status()
        assert state["active_ids"] == [_EVENT] and state["archived"] == 0
        assert state["seen"] == int(not pending)


def test_opening_existing_journal_adds_pending_no_write_state(tmp_path):
    backend = backend_for(tmp_path)
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as before:
        database = before.journal.live
        before.journal.enqueue(_EVENT, _NOTICE, 32, 32)
    with sqlite3.connect(database) as legacy:
        legacy.execute("ALTER TABLE turns DROP COLUMN no_write")
        legacy.execute("ALTER TABLE turns DROP COLUMN write_intent")
    with Executive(tmp_path, backend_for(tmp_path), Policy(idle_seconds=60)) as after:
        assert after.chat(_NOTICE, _EVENT)["acquired"]
        assert after.status()["seen"] == 1


@pytest.mark.parametrize("change", [None, "canonical", "event_id", "scope"])
def test_full_fast_queue_recovers_only_the_original_authenticated_notice(tmp_path, change):
    first = backend_for(tmp_path)
    first.store.fast_capacity = 1
    first.acquire("occupied", "Ты любишь пироги")
    with Executive(tmp_path, first, Policy(idle_seconds=60)) as before:
        with pytest.raises(DeferredTurn):
            before.chat(_NOTICE, _EVENT)
        database = before.journal.live
        assert before.journal.history(4) == []
        assert before.status()["seen"] == 1 and before.status()["inbox"] == 1
    if change:
        with sqlite3.connect(database) as db:
            ticket = json.loads(db.execute("SELECT write_intent FROM turns WHERE id=?", (_EVENT,)).fetchone()[0])
            ticket[change] += " другой"
            db.execute("UPDATE turns SET write_intent=? WHERE id=?", (json.dumps(ticket), _EVENT))
    cold = backend_for(tmp_path)
    cold._assessor = SimpleNamespace(classify=lambda text: pytest.fail("Authenticated pending decision was reclassified"))
    assert cold.consolidate(lambda stage: None)["passed"]
    with Executive(tmp_path, cold, Policy(idle_seconds=60)) as after:
        if change:
            with pytest.raises(MemoryCompatibilityError, match="signed owner"):
                after.chat(_NOTICE, _EVENT)
            assert after.status()["seen"] == 1 and after.status()["inbox"] == 1
        else:
            assert after.chat(_NOTICE, _EVENT)["acquired"]
            assert after.status()["seen"] == 2 and after.status()["inbox"] == 0
            assert cold.generate(QUESTION)["text"] == "торты"
            with sqlite3.connect(database) as db:
                assert db.execute("SELECT write_intent FROM turns WHERE id=?", (_EVENT,)).fetchone()[0] is None


def test_foreign_session_and_cold_abi_rejected(tmp_path):
    backend = backend_for(tmp_path)
    backend.acquire("1", "Ты любишь торты")
    other = MemoryAuthority(LocalSession.create())
    with pytest.raises(MemoryAccessError):
        NeuralBackend(tmp_path / "weights", runtime=TinyRuntime(), authority=other,
                      session=backend.store.authority.local_session)
    runtime = TinyRuntime()
    runtime.abi = "b" * 64
    with pytest.raises(MemoryCompatibilityError):
        NeuralBackend(tmp_path / "weights", runtime=runtime)
    assert backend.status()["seen"] == 1 and backend.generate(QUESTION)["text"] == "торты"


def test_reply_corruption_keeps_the_active_episode_out_of_history_and_archive(tmp_path):
    with Executive(tmp_path, backend_for(tmp_path), Policy(idle_seconds=60)) as alice:
        original = alice.chat(_NOTICE, _EVENT)
        changed = dict(original, text="Подменённый текст", error="changed")
        with sqlite3.connect(alice.journal.live) as db:
            db.execute("UPDATE turns SET reply=? WHERE id=?", (json.dumps(changed), _EVENT))
        for read in (lambda: alice.journal.history(4), lambda: alice.journal.result(_EVENT),
                     lambda: alice.journal.prune(0)):
            with pytest.raises(MemoryCompatibilityError, match="reply differs"):
                read()
        assert alice.journal.status()["active_ids"] == [_EVENT]
        assert not alice.journal.archive.exists()


def test_eviction_matches_the_turn_acknowledged_by_archive(tmp_path, monkeypatch):
    with Executive(tmp_path, backend_for(tmp_path), Policy(idle_seconds=60)) as alice:
        reply = alice.chat(_NOTICE, _EVENT)
        journal = alice.journal
        readback = journal._archived

        def change_after_archive_commit(event_id):
            acknowledged = readback(event_id)
            with sqlite3.connect(journal.live) as db:
                db.execute("UPDATE turns SET body=? WHERE id=?", ("Другая реплика", event_id))
            return acknowledged

        with monkeypatch.context() as patch:
            patch.setattr(journal, "_archived", change_after_archive_commit)
            with pytest.raises(MemoryCompatibilityError, match="changed before archive"):
                journal.prune(0)
        assert journal.status()["active_ids"] == [_EVENT]
        with sqlite3.connect(journal.live) as db:
            assert db.execute("SELECT body FROM turns WHERE id=?", (_EVENT,)).fetchone()[0] == "Другая реплика"
            db.execute("UPDATE turns SET body=? WHERE id=?", (_NOTICE, _EVENT))
        journal.prune(0)
        assert journal.status()["archived"] == 1 and journal.result(_EVENT) == reply


def test_legacy_completed_active_reply_migrates_once_and_survives_eviction(tmp_path):
    with Executive(tmp_path, backend_for(tmp_path), Policy(idle_seconds=60)) as alice:
        reply = alice.chat(_NOTICE, _EVENT)
        live = alice.journal.live
    with sqlite3.connect(live) as db:
        db.execute("ALTER TABLE turns DROP COLUMN reply_sha256")
    with Executive(tmp_path, backend_for(tmp_path), Policy(idle_seconds=60)) as cold:
        assert cold.journal.result(_EVENT) == reply
        assert cold.journal.history(1)[-1]["content"] == reply["text"]
        cold.journal.prune(0)
        assert cold.journal.result(_EVENT) == reply
