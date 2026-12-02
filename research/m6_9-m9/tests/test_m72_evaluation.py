from dataclasses import dataclass

from scripts.m72_eval import Target, judge, plan


@dataclass(frozen=True)
class Event:
    kind: str
    value: str
    text: str
    order: int


@dataclass(frozen=True)
class Scenario:
    owner: str
    versions: tuple
    dynamic: str = "preference"


@dataclass(frozen=True)
class Case:
    text: str
    kind: str | None
    op: str
    expected: tuple
    metric: str
    wording: str = "new"


def sequence(name, values):
    return Scenario(name, tuple((Event("preference", v, f"Ты любишь {v}", i),) for i, v in enumerate(values)))


def cases(s, v):
    vals = tuple(events[0].value for events in s.versions[:v])
    rows = [Case("Что ты любишь?", s.dynamic, "current", vals[-1:], "cold" if v == 1 else "current"),
            Case("Сколько будет дважды два?", None, "ordinary", (), "ordinary")]
    if v > 1:
        rows.extend([Case("Что ты любила сначала?", s.dynamic, "first", vals[:1], "history"),
                     Case("Как менялись вкусы?", s.dynamic, "timeline", vals, "timeline"),
                     Case("Как тебя зовут?", "name", "current", (s.owner,), "retention")])
    return tuple(rows)


def test_plans_keep_labels_out_of_cold_workers_and_restore_every_revision():
    a = sequence("owner-a", ("чай",))
    b = sequence("owner-b", ("кофе", "сок", "вода"))
    stages, targets = plan({"canonical": [a, b]}, cases)
    operations = stages["restart"]["commands"]
    assert [x["restore"] for x in operations if "restore" in x] == ["v1", "v2", "v3"]
    assert all(set(c) == {"id", "owner", "source", "text", "disabled", "version"} for s in stages.values()
               for c in s["commands"] if "restore" not in c)
    real_commands = [c for s in stages.values() for c in s["commands"] if "id" in c]
    assert all(c["disabled"] == (targets[c["id"]].role == "baseline") for c in real_commands)
    assert stages["restart"]["resume_latest"] == {"canonical.owner-a": "v1", "canonical.owner-b": "v3"}
    swap = [t for t in targets.values() if t.role == "swap"]
    assert len(swap) == 6
    assert sum(t.role == "isolation" for t in targets.values()) == 2
    assert all(len(t.references) == 2 for t in swap)


def test_causal_control_requires_distinct_correct_responses_and_identical_inputs():
    a = Case("Что ты любишь?", "preference", "current", ("чай",), "current")
    b = Case(a.text, "preference", "current", ("сок",), "current")
    targets = {0: Target("holdout", "normal", a), 1: Target("holdout", "normal", b),
               2: Target("holdout", "swap", b, (0, 1))}
    common = {"prompt": a.text, "input_ids": [5], "version": "v1"}
    rows = {0: {**common, "text": "чай", "generated_ids": [1], "weights_sha256": "a", "scope": "user/a"},
            1: {**common, "text": "сок", "generated_ids": [2], "weights_sha256": "b", "scope": "user/b"}}
    rows[2] = dict(rows[1])

    def gates():
        result = judge(targets, rows, lambda c, text: text == c.expected[0], {}, require_isolation=set())
        return result["panels"]["holdout"]["gates"]

    assert gates()["swap"]
    rows[0]["text"] = "не знаю"
    assert not gates()["swap"]
    rows[0]["text"] = "чай"
    rows[2]["input_ids"] = [8]
    assert not gates()["swap"]


def test_cold_baseline_calls_generation_without_any_tensor_state(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    from alice.memory.m72_storage import EventState, EventStore
    from alice.memory.neural import MemoryAuthority
    from alice.runtime.session import LocalSession
    from scripts import m72_eval

    authority = MemoryAuthority(LocalSession.create())
    session = authority.issue_verified_session("test-owner")
    store = EventStore(tmp_path / "weights", authority, "0" * 64)
    scope = session.user_scope
    data = {"v": torch.ones(1)}
    store.save_event(authority.grant(session, scope, "write"), EventState(scope, None, {}), data, "v1")
    calls = []
    tok = SimpleNamespace(decode=lambda ids, **kwargs: str(ids))
    core = SimpleNamespace(tokenizer=tok, encode=lambda system, prompt: {"input_ids": torch.tensor([[9]])})

    def generate(state, prompt):
        calls.append(state)
        out = [int(state is not None)]
        return {"generated_ids": out, "input_ids": [9], "text": str(out)}

    rt = SimpleNamespace(generate=generate, core=core, system_prompt="sys")
    monkeypatch.setattr(m72_eval, "open_worker", lambda args, owners: (rt, store, {"test-owner": session}, {}))
    monkeypatch.setattr(m72_eval, "runtime_signatures", lambda rt: {})
    args = SimpleNamespace(plan=tmp_path / "input.json", output=tmp_path / "output.json", resume=False)
    common = {"owner": "test-owner", "source": "test-owner", "text": "Сколько будет дважды два?", "version": "v1"}
    m72_eval.write(args.plan, {"owners": ["test-owner"], "commands":
                   [{**common, "id": i, "disabled": bool(i)} for i in (0, 1)]})
    m72_eval.cold_worker(args)
    assert calls[1] is None and torch.equal(calls[0]["v"], data["v"])
    rows = m72_eval.read(args.output)["rows"]
    assert [r["disabled"] for r in rows] == [False, True] and rows[0]["generated_ids"] != rows[1]["generated_ids"]
