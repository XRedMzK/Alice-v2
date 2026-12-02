"""Controller integration tests use tiny tensors; real generation is qualified separately on GPU."""
from threading import RLock
from types import SimpleNamespace

import pytest
import torch

from alice.memory.neural import MemoryAccessError, MemoryAuthority, MemoryCompatibilityError
from alice.runtime.m9_neural import NeuralBackend
from alice.runtime.session import LocalSession


QUESTION = "Что ты любишь сейчас?"


class Tokenizer:
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, value, add_special_tokens=False):
        return list(map(ord, value))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if i != 0 or not skip_special_tokens)

    def apply_chat_template(self, turns, **_kwargs):
        return "\n".join(turn["role"] + " " + turn["content"] for turn in turns)

    def __call__(self, prompt, **_kwargs):
        class Batch(dict):
            def to(self, _device):
                return self

        return Batch(input_ids=torch.tensor([self.encode(prompt)]))


class TinyRuntime:
    abi = "9" * 64
    config = {"max_event_tokens": 32, "generation": {"max_new_tokens": 2}}
    system_prompt = "Алиса"
    invalid_candidate = False

    def __init__(self):
        self.core = SimpleNamespace(tokenizer=Tokenizer(), device="cpu", _execution_lock=RLock(),
                                    model=SimpleNamespace(generate=self.ordinary))
        self.bridge = SimpleNamespace(reader=SimpleNamespace(classify=self.route))

    @staticmethod
    def ordinary(input_ids, **_kwargs):
        return torch.cat([input_ids, torch.tensor([[ord("Д"), 0]])], dim=1)

    @staticmethod
    def route(core, question):
        return ("preference", "current") if question == QUESTION else (None, "ordinary")

    @staticmethod
    def empty_mem():
        return {"domains": torch.empty(0, dtype=torch.long), "w": torch.empty((0, 32), dtype=torch.long)}

    empty_fast = empty_mem

    def encode_fast(self, canonical):
        ids = self.core.tokenizer.encode(canonical.split()[-1])
        return {"domains": torch.tensor([0]), "w": torch.tensor([ids + [0] * (32 - len(ids))])}

    def consolidate(self, parent, notices):
        rows = [parent] + [self.encode_fast(notice) for notice in notices]
        return {k: torch.cat([r[k] for r in rows]) for k in parent}

    def generate(self, mem, fast, question):
        banks = [b for b in (mem, fast) if b is not None]
        weights = torch.cat([b["w"] for b in banks])
        ids = [int(v) for v in weights[-1] if v] if len(weights) and not self.invalid_candidate else [ord("?")]
        domain, operation = self.route(self.core, question)
        reply = self.core.tokenizer.decode(ids)
        return {"input_ids": self.core.tokenizer.encode(question), "generated_ids": [*ids, 0],
                "selected_slots": [len(weights) - 1], "domain": domain, "operation": operation,
                "text": reply, "raw_text": reply}


def make_backend(root):
    return NeuralBackend(root, runtime=TinyRuntime())


def test_dialogue_opens_private_observer_only_on_acquisition_and_closes_once(tmp_path, monkeypatch):
    from alice.runtime import m9_dense_acquisition, m9_scene_host, m9_semantic_device
    from alice.runtime.m9_executive import Executive, Policy
    from alice.runtime.m9_source_witness import GroundedReading

    calls = []
    class Observer:
        def __init__(self):
            calls.append("opened")

        def extract(self, text):
            calls.append(text)
            return "preference", "гречка"

        def assess(self, text, domain, span, value):
            calls.append((domain, span, value))
            return (GroundedReading("support", text), GroundedReading("support", text))

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(m9_scene_host, "SceneHost", Observer)
    monkeypatch.setattr(m9_semantic_device.ObservationDevice, "from_runtime", lambda runtime: object())
    monkeypatch.setattr(m9_dense_acquisition, "SemanticAcquirer",
                        lambda device: SimpleNamespace(classify_with_source=lambda text: None))
    backend = make_backend(tmp_path / "neural")
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as runtime:
        assert not runtime.chat(QUESTION)["acquired"]
        assert calls == []
        source = "Твой любимый выбор — гречка."
        assert runtime.chat(source)["acquired"]
        assert runtime.chat(QUESTION)["text"] == "гречка"
        assert calls == ["opened", source, ("preference", "гречка", "гречка")]
    runtime.close()
    assert calls[-1] == "closed" and calls.count("closed") == 1


class Interrupt(Exception):
    pass


@pytest.mark.parametrize("boundary", ["before_snapshot", "before_fit", "after_fit", "candidate_staged",
                                      "before_validation_read", "after_validation_read", "validated"])
def test_interrupt_and_resume_are_atomic(tmp_path, boundary):
    backend = make_backend(tmp_path)
    backend.acquire("1", "Ты любишь Я", "raw-digest-1")
    first = backend.consolidate(lambda _: None)
    backend.acquire("2", "Теперь ты любишь Ю", "raw-digest-2")
    before = backend.status()

    def stop(stage):
        if stage == boundary:
            raise Interrupt

    with pytest.raises(Interrupt):
        backend.consolidate(stop)
    cold = make_backend(tmp_path)
    assert cold.status() == before
    assert cold.generate(QUESTION)["text"] == "Ю"
    rows = cold.consolidate(lambda _: None)
    assert rows["passed"] and rows["consolidated"] == 1
    assert rows["version"] != first["version"]
    assert len(rows["evaluation"]["reads"]) == 2
    assert not list(tmp_path.rglob("W_fast/*.safetensors"))
    assert cold.acquire("2", "Теперь ты любишь Ю", "raw-digest-2")["idempotent"]
    with pytest.raises(MemoryCompatibilityError):
        cold.acquire("2", "Теперь ты любишь Ю", "different-digest")


def test_invalid_candidate_keeps_fast_and_published_parent(tmp_path):
    backend = make_backend(tmp_path)
    backend.acquire("1", "Ты любишь Я")
    backend.consolidate(lambda _: None)
    backend.acquire("2", "Теперь ты любишь Ю")
    before = backend.status()
    backend.runtime.invalid_candidate = True
    result = backend.consolidate(lambda _: None)
    assert not result["passed"] and not result["changed"] and backend.status() == before


def test_only_ordinary_dialogue_sees_active_context_even_while_archive_is_unavailable(tmp_path):
    backend = make_backend(tmp_path)
    backend.acquire("1", "Ты любишь Я")
    archive = next(tmp_path.rglob("episodes"))
    archive.rename(archive.with_name("unavailable"))
    history = [{"role": "user", "content": "МаркерАктивногоКонтекста"},
               {"role": "assistant", "content": "Слушаю."}]
    memory = backend.generate(QUESTION, history)
    assert memory["input_mode"] == "single_turn" and memory["history_turns"] == 0
    assert memory["input_ids"] == backend.runtime.core.tokenizer.encode(QUESTION)
    ordinary = backend.generate("Продолжим беседу.", history)
    assert ordinary["input_mode"] == "active_dialogue" and ordinary["history_turns"] == 2
    assert history[0]["content"] in backend.runtime.core.tokenizer.decode(ordinary["input_ids"])
    old = [{"role": "user", "content": "X" * 2048}, {"role": "assistant", "content": "Z"}]
    trimmed = backend.generate("Продолжим беседу.", [*old, *history])
    assert trimmed["input_ids"] == ordinary["input_ids"]


def test_scope_and_capacity_derive_from_verified_host(tmp_path):
    auth = MemoryAuthority(LocalSession.create())
    alice = NeuralBackend(tmp_path, runtime=TinyRuntime(), authority=auth,
                          session=auth.issue_verified_session("Alice-A"))
    bob = NeuralBackend(tmp_path, runtime=alice.runtime, authority=auth,
                        session=auth.issue_verified_session("Alice-B"))
    alice.acquire("same", "Ты любишь Я")
    bob.acquire("same", "Ты любишь Ю")
    assert alice.owner_scope != bob.owner_scope
    assert alice.generate(QUESTION)["text"] == "Я" and bob.generate(QUESTION)["text"] == "Ю"
    with pytest.raises(MemoryAccessError):
        bob.store.authorize_read(bob.read, alice.store.load(alice.read))
    assert alice.can_encode("Я") and not alice.can_encode("я" * 33) and not alice.can_encode("\0")
    assert alice.can_consolidate()


def test_open_replays_signed_cleanup_even_without_next_write(tmp_path):
    backend = make_backend(tmp_path)
    backend.acquire("1", "Ты любишь Я")
    original = backend.store._clean

    def crash_after_publish(owner, head):
        if head["cleanup"]:
            raise Interrupt
        original(owner, head)

    backend.store._clean = crash_after_publish
    with pytest.raises(Interrupt):
        backend.consolidate(lambda _: None)
    assert backend.status()["version"] and list(tmp_path.rglob("W_fast/*.safetensors"))
    cold = make_backend(tmp_path)
    assert cold.generate(QUESTION)["text"] == "Я" and not list(tmp_path.rglob("W_fast/*.safetensors"))


def test_admission_reserves_actual_frozen_chat_template_budget(tmp_path):
    from pathlib import Path
    from transformers import AutoTokenizer
    from alice.runtime.m9_neural import InputLimit

    backend = make_backend(tmp_path)
    snapshot = Path(__file__).resolve().parents[1] / "models/m7-qwen3-0.6b"
    backend.runtime.core.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    backend.admit("Сколько цифр в этом числе?")
    with pytest.raises(InputLimit):
        backend.admit("4" * 2048)


def test_short_sleep_windows_eventually_validate_all_real_horizons_and_publish(tmp_path):
    backend = make_backend(tmp_path)
    for i, value in enumerate(("чай", "торты", "пироги", "кекс")):
        backend.acquire(str(i), "Ты любишь " + value)
    before = backend.status()
    runs = []

    def one_operation(stage):
        if stage in ("after_fit", "after_validation_read"):
            runs.append(stage)
            raise Interrupt

    for _ in range(8):
        with pytest.raises(Interrupt):
            backend.consolidate(one_operation)
        assert backend.status() == before
        assert not list(tmp_path.rglob("W_mem/*/manifest.json"))
        assert len(backend._work.rows) <= backend.store.fast_capacity
    result = backend.consolidate(one_operation)
    assert runs == ["after_fit"] * 4 + ["after_validation_read"] * 4
    assert result["passed"] and result["consolidated"] == 4
    assert len(result["evaluation"]["reads"]) == 4 and backend._work is None


def test_sleep_cache_invalidated_when_new_event_changes_snapshot(tmp_path):
    backend = make_backend(tmp_path)
    backend.acquire("0", "Ты любишь чай")

    def stop(stage):
        if stage == "after_validation_read":
            raise Interrupt

    with pytest.raises(Interrupt):
        backend.consolidate(stop)
    backend.acquire("1", "Теперь ты любишь торты")
    stages = []
    result = backend.consolidate(stages.append)
    assert stages.count("before_fit") == stages.count("before_validation_read") == 2
    assert result["passed"] and backend.generate(QUESTION)["text"] == "торты"


def test_a_changed_reloaded_candidate_cannot_reuse_validation_output(tmp_path):
    backend = make_backend(tmp_path)
    backend.acquire("0", "Ты любишь чай")

    def stop(stage):
        if stage == "after_validation_read":
            raise Interrupt

    with pytest.raises(Interrupt):
        backend.consolidate(stop)
    # Inject a fault in a previously completed private row between SLEEP windows.
    # Its new staged bytes must obtain a fresh generated answer and fail validation.
    backend._work.rows[0]["w"][0, 0] = ord("Х")
    stages = []
    rejected = backend.consolidate(stages.append)
    assert not rejected["passed"] and stages.count("after_validation_read") == 1
    assert backend._work is None and backend.status()["version"] is None
    assert backend.consolidate(stages.append)["passed"]


def test_executive_admits_only_the_verified_source_span(tmp_path):
    from alice.runtime.m9_executive import Executive, Policy
    from alice.runtime.m9_acquisition import classify_utterance

    class Responses:
        def __init__(self):
            self.verified = False

        def classify(self, text):
            return classify_utterance(text) if self.verified else None

    backend = make_backend(tmp_path / "neural")
    responses = Responses()
    backend._assessor = responses
    utterance = "Ты любишь пончик"
    assert backend.observation(utterance) is None
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as runtime:
        assert not runtime.chat(utterance, "unverified")["acquired"]
        assert backend.status()["seen"] == 0
        responses.verified = True
        assert runtime.chat(utterance, "verified")["acquired"]
        assert backend.generate(QUESTION)["text"] == "пончик"
        assert runtime.chat(utterance, "verified")["acquired"]
        assert backend.status()["seen"] == 1
