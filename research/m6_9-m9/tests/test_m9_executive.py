import errno
from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading
import time

import pytest

from alice.memory.neural import MemoryCapacityError, MemoryCompatibilityError
from alice.runtime.m9_executive import Executive, Policy, DeferredTurn
from alice.runtime.m9_neural import InputLimit


class Probe:
    owner_scope = "user/local:test"
    abi = "a" * 64

    def __init__(self):
        self.rows = {}
        self.committed = set()
        self.version = None
        self.histories = []
        self.fit_started = threading.Event()
        self.stall = False
        self.resources = True
        self.capacity = 32

    def can_consolidate(self):
        return self.resources

    def can_encode(self, value):
        return True

    def observation(self, text):
        from alice.runtime.m9_acquisition import classify_utterance
        return classify_utterance(text)

    def admit(self, text):
        if len(text) + 58 > 2048:
            raise InputLimit("Input does not fit")

    def acquire(self, event_id, canonical, source_id):
        if event_id not in self.rows and self.status()["pending"] >= self.capacity:
            raise MemoryCapacityError("full")
        self.rows.setdefault(event_id, (canonical, source_id))

    def generate(self, text, history=()):
        self.histories.append(list(history))
        return {"text": "Ответ", "generated_ids": [123]}

    def status(self):
        return {"pending": len(self.rows.keys() - self.committed), "seen": len(self.rows),
                "version": self.version}

    def consolidate(self, checkpoint):
        self.fit_started.set()
        while self.stall:
            checkpoint("before_fit")
            time.sleep(0.002)
        checkpoint("validated")
        count = self.status()["pending"]
        self.committed.update(self.rows)
        self.version = len(self.committed)
        return {"version": self.version, "passed": True, "changed": True, "consolidated": count}


def policy(**options):
    return Policy(**{"idle_seconds": .04, "sleep_seconds": .04, "context_turns": 1,
                     "retry_seconds": .08, **options})


def until(predicate, limit=4):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    raise AssertionError("Timed out waiting for the executive")


def test_automatic_publication_and_safe_foreground_preemption(tmp_path):
    backend = Probe()
    backend.stall = True
    with Executive(tmp_path, backend, policy()) as runtime:
        receipt = runtime.chat("Ты любишь торты", "1")
        assert receipt["acquired"]
        assert backend.fit_started.wait(3)
        runtime.chat("Сколько будет дважды два?", "2")
        state = runtime.status()
        assert state["mode"] == "ACTIVE" and state["pending"] == 1 and state["version"] is None
        assert state["background"][-1]["outcome"] == "paused"
        assert [(item["from"], item["to"]) for item in state["transitions"]] == [
            ("ACTIVE", "IDLE"), ("IDLE", "SLEEP"), ("SLEEP", "ACTIVE")]
        backend.stall = False
        until(lambda: runtime.status()["pending"] == 0)
        assert runtime.chat("Ты любишь торты", "1") == receipt
        assert runtime.status()["seen"] == 1


def test_archiving_only_after_durable_matching_readback(tmp_path, monkeypatch):
    backend = Probe()
    with Executive(tmp_path, backend, policy(idle_seconds=60)) as runtime:
        first = runtime.chat("Ты любишь торты", "source")
        original = runtime.journal._archived

        def full_disk(_):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(runtime.journal, "_archived", full_disk)
        runtime.chat("Расскажи о ветре.", "weather")
        assert runtime.status()["active_ids"] == ["source", "weather"]
        assert runtime.status()["archived"] == 0 and runtime.status()["archive_error"]
        monkeypatch.setattr(runtime.journal, "_archived", original)
        runtime.chat("Сколько минут в часе?", "hour")
        assert runtime.status()["active_ids"] == ["hour"]
        assert runtime.status()["archived"] == 2 and runtime.status()["archive_error"] is None
        assert backend.histories[-1] == [{"role": "user", "content": "Расскажи о ветре."},
                                         {"role": "assistant", "content": "Ответ"}]
        with sqlite3.connect(runtime.journal.live) as db:
            assert db.execute("SELECT body,reply FROM turns WHERE id='source'").fetchone() == (None, None)
        assert runtime.chat("Ты любишь торты", "source") == first
        with pytest.raises(MemoryCompatibilityError):
            runtime.chat("Ты любишь пироги", "source")


def test_context_archive_unwritable_retains_source_and_bounds_intake(tmp_path):
    backend = Probe()
    with Executive(tmp_path, backend, policy(idle_seconds=60, queue_limit=1)) as runtime:
        runtime.journal.archive.mkdir()
        runtime.chat("Один", "1")
        runtime.chat("Два", "2")
        assert runtime.status()["active_ids"] == ["1", "2"]
        with pytest.raises(MemoryCapacityError):
            runtime.chat("Три", "3")
        runtime.journal.archive.rmdir()
        assert runtime.chat("Три", "3")
        assert runtime.status()["archived"] == 2


def test_queued_when_fast_full_recovered_automatically_in_order(tmp_path):
    backend = Probe()
    backend.capacity = 1
    with Executive(tmp_path, backend, policy()) as runtime:
        runtime.chat("Ты любишь торты", "1")
        with pytest.raises(DeferredTurn):
            runtime.chat("Теперь ты любишь пироги", "2")
        until(lambda: runtime.status()["version"] == 2)
        assert runtime.status()["inbox"] == runtime.status()["pending"] == 0
        assert runtime.chat("Теперь ты любишь пироги", "2")["acquired"]


def test_resources_and_sleep_deadline_preserve_head(tmp_path):
    backend = Probe()
    backend.resources = False
    with Executive(tmp_path, backend, policy(sleep_budget=.05)) as runtime:
        runtime.chat("Ты любишь торты", "1")
        until(lambda: any(v["outcome"] == "resource_limit" for v in runtime.status()["background"]))
        backend.stall = True
        backend.resources = True
        until(lambda: any(v.get("reason") == "budget" for v in runtime.status()["background"]))
        assert runtime.status()["pending"] == 1 and backend.version is None
        backend.stall = False
        until(lambda: backend.version == 1)


def test_single_writer_lease_and_restart(tmp_path):
    backend = Probe()
    with Executive(tmp_path, backend, policy(idle_seconds=60)) as runtime:
        with pytest.raises(BlockingIOError):
            Executive(tmp_path, backend)
        first = runtime.chat("Ты любишь торты", "1")
    with Executive(tmp_path, backend, policy(idle_seconds=60)) as restored:
        assert restored.chat("Ты любишь торты", "1") == first
        assert len(backend.histories) == 1


def test_concurrent_duplicate_delivery_has_one_reply_and_one_memory(tmp_path):
    backend = Probe()
    with Executive(tmp_path, backend, policy(idle_seconds=60)) as runtime:
        def deliver(_):
            return runtime.chat("Ты любишь торты", "same")

        with ThreadPoolExecutor(max_workers=6) as pool:
            replies = list(pool.map(deliver, range(12)))
        assert all(reply == replies[0] for reply in replies)
        assert len(backend.histories) == len(backend.rows) == 1
        assert runtime.status()["active_ids"] == ["same"]


def test_input_limit_rejects_before_admission_and_recovers_legacy_queue(tmp_path):
    text = "4" * 2048
    with Executive(tmp_path, Probe(), policy(idle_seconds=60)) as runtime:
        with pytest.raises(InputLimit):
            runtime.chat(text, "new")
        assert runtime.status()["inbox"] == 0 and runtime.status()["active_ids"] == []
        # Simulate a turn admitted by the runtime before token-budget preflight existed.
        runtime.journal.enqueue("old", text, 32, 33)
        assert runtime.chat("Добрый день", "ok")["text"] == "Ответ"
        assert not runtime.backend.histories[-1]
        assert runtime.status()["inbox"] == 0
        with pytest.raises(InputLimit):
            runtime.chat(text, "old")


def test_replay_rejects_substituted_archive_with_valid_local_checksum(tmp_path):
    import json
    from alice.runtime.m9_context import digest, packed

    with Executive(tmp_path, Probe(), policy(context_turns=0, idle_seconds=60)) as runtime:
        runtime.chat("Ты любишь торты", "id")
        with sqlite3.connect(runtime.journal.archive) as db:
            episode = json.loads(db.execute("SELECT episode FROM episodes WHERE id='id'").fetchone()[0])
            episode["reply"]["text"] = "другая запись"
            raw = packed(episode)
            db.execute("UPDATE episodes SET episode=?,sha=? WHERE id='id'", (raw, digest(raw)))
        with pytest.raises(MemoryCompatibilityError):
            runtime.chat("Ты любишь торты", "id")
