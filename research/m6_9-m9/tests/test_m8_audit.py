import hashlib
import hmac
import json
from types import SimpleNamespace

import pytest

from scripts.m8_audit import canonical, check_isolation, score_reads, signed, verify_plan, verify_raw


class Tokens:
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: "answer" if skip_special_tokens else "raw")

    @staticmethod
    def inputs(question):
        return [1, 2]

    @staticmethod
    def outputs(values):
        return [int(i) for i in values] + [3]


def example(owner="A"):
    return dict(question="memory?", id=owner, owner=owner, source="mem")


def result(owner="A", token=5):
    return {**example(owner), "input_ids":[1,2], "generated_ids":[token,3], "text":"answer", "raw_text":"raw",
            "weights_sha256":owner, "version":"v1"}


def key(owner, value):
    return dict(metrics=["cold"], owner=owner, public=False, kind="preference", op="current", values=[str(value)])


def test_rejects_oracle_phase_or_extra_user_turn():
    with pytest.raises(ValueError):
        verify_plan([{**example(), "values":["target"]}], [example()])
    with pytest.raises(ValueError, match="unclean"):
        verify_raw(Tokens(), {**result(), "input_ids":[1, 5, 2]}, example())


def test_scores_raw_eos_and_owner_switch_separately():
    rows = [result(), result("B", 6)]
    plans = [example(), example("B")]
    keys = {"A":key("A",5), "B":key("B",6)}
    assert score_reads(Tokens(),rows,plans,keys)[1]["cold"] == 2
    assert check_isolation(Tokens(),rows,keys,[("A","B","preference")]) == 1
    rows[0]["generated_ids"] = [5]
    assert score_reads(Tokens(),rows,plans,keys)[1]["cold"] == 1
    with pytest.raises(ValueError, match="bidirectional"):
        check_isolation(Tokens(),rows,keys,[("A","B","preference")])


def test_rollback_compares_with_prior_outputs_and_digest():
    rows, plan = [result()], [example()]
    keys = {"A":key("A",8)}
    totals, correct, _ = score_reads(Tokens(), rows, plan, keys, restored={("A","memory?"):result()})
    assert totals["cold"] == correct["cold"] == 1
    with pytest.raises(ValueError, match="pre-update"):
        score_reads(Tokens(),rows,plan,keys,restored={("A","memory?"):{**result(),"weights_sha256":"B"}})


def test_manifest_tamper(tmp_path):
    path=tmp_path / "manifest.json"
    key=b"demo-local-key"
    root={"scope":"user/A"}
    signature=hmac.new(key,canonical(root),hashlib.sha256).hexdigest()
    path.write_text(json.dumps({**root,"signature":signature}))
    assert signed(path,key) == root
    path.write_text(json.dumps({"scope":"user/B","signature":signature}))
    with pytest.raises(ValueError, match="signature"):
        signed(path,key)
