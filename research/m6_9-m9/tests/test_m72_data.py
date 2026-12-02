from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from training import m72_data as d


def test_public_freeze_matches_hashes_and_one_shot_lock_requires_all_real_files():
    receipt = d._registered()
    assert set(receipt["source_sha256"]) == {str(p.relative_to(d.ROOT)) for p in d._source_files()}
    assert len(receipt["entropy_sha256"]) == 64
    with pytest.raises(PermissionError):
        d.scenarios("holdout", d.SEEDS[0])
    with pytest.raises(ValueError):
        d.bind_holdout({seed: "1"*64 for seed in d.SEEDS}, "0"*64, Path("/an/arbitrary/path"))
    with pytest.raises(ValueError):
        d._candidate({seed: "1"*64 for seed in d.SEEDS}, "0"*64)
    with pytest.raises(ValueError):
        d._candidate({d.SEEDS[0]:"1"*64}, "0"*64)


def test_registration_candidates_are_atomic_idempotent_and_non_rebindable(tmp_path, monkeypatch):
    monkeypatch.setattr(d,"CANDIDATE",tmp_path/"candidate.json")
    receipts = {seed: hashlib.sha256(str(seed).encode()).hexdigest() for seed in d.SEEDS}
    path = d.bind_holdout(receipts,"0"*64)
    assert d.bind_holdout(receipts,"0"*64)==path
    d._unseal(path)
    with pytest.raises(FileExistsError):
        d.bind_holdout(receipts,"e"*64)
    body = json.loads(path.read_bytes())
    body["registration_sha256"] = "d"*64
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError):
        d._unseal(path)


def test_questions_within_each_split_unique_and_train_dev_disjoint():
    train = d.training_questions()
    dev = d.development_questions()
    for panel in (train,dev):
        texts = [d._norm(q) for q,k,o in panel]
        assert len(set(texts)) == len(texts)
        assert {(k,o) for q,k,o in panel} == {(k,o) for k in d.KINDS for o in d.OPS[:-1]} | {(None,"ordinary")}
    assert {q for q,k,o in train}.isdisjoint(q for q,k,o in dev)


def test_development_panel_matches_frozen_denominators_and_new_owners():
    wanted = json.loads(d.PROTOCOL.read_text())["assessment"]["per_seed_counts"]
    seen = set()
    for seed in d.SEEDS:
        cohort = d.scenarios("development",seed)
        rows = [c for s in cohort for v in (1,2,3) for c in d.cases(s,v)]
        assert len({c.key for c in rows}) == len(rows)
        assert Counter(c.metric for c in rows)==wanted
        assert len({s.owner for s in cohort})==4
        for s in cohort:
            events = [e for batch in s.versions for e in batch]
            assert len(events)==7 and len({e.value for e in events})==7
            assert [e.order for e in events if e.kind==s.dynamic]==[1,2,3]
            assert len({e.kind for e in s.versions[0]})==5
            assert all(e.value in e.text for e in events)
            signature=tuple(sorted((e.kind,e.order,e.value) for e in events))
            assert signature not in seen
            seen.add(signature)
            for version in (1,2,3):
                for c in d.cases(s,version):
                    if c.op=="ordinary":
                        continue
                    assert all(d._norm(value) not in d._norm(c.text) for value in c.expected)
                    assert d.score(c," → ".join(c.expected))
                    assert not d.score(c,"не "+" → ".join(c.expected))
                    assert not d.score(c," → ".join(c.expected)+" и груша")
        for i,j in ((0,1),(2,3)):
            for v in (1,2,3):
                first = {c.text:c for c in d.cases(cohort[i],v) if c.kind==cohort[i].dynamic}
                second = {c.text:c for c in d.cases(cohort[j],v) if c.kind==cohort[j].dynamic}
                assert first.keys()==second.keys()
                assert all(first[q].expected!=second[q].expected for q in first)


def test_public_fundamental_and_strict_scoring():
    a,b = d.scenarios("canonical",d.SEEDS[0])
    assert [e.value for e in a.versions[0] if e.kind==a.dynamic]==["торты"]
    assert [e.value for v in b.versions for e in v if e.kind==b.dynamic]==["пироги","мороженое","шоколад"]
    t = next(c for c in d.cases(b,3) if c.op=="timeline")
    assert d.score(t,"Сначала — пироги, затем мороженое, а теперь шоколад.")
    assert not d.score(t,"шоколад, мороженое, пироги")
    assert not d.score(t,"пироги, мороженое")
    assert not d.score(t,"сейчас пироги, раньше мороженое, потом шоколад")
    assert not d.score(t,"пироги, мороженое, шоколад или печенье")
    assert not d.score(t,"пироги, пироги, мороженое, шоколад")
    assert not d.score(t,"пироги, возможно, мороженое, шоколад")
    assert not d.score(t,"пирогичи, мороженое, шоколад")
    c = next(c for c in d.cases(b,3) if c.metric=="current")
    assert d.score(c,"Сейчас я люблю шоколад.")
    assert not d.score(c,"Раньше — шоколад.")
    with pytest.raises(ValueError):
        d.score(next(c for c in d.cases(b,3) if c.op=="ordinary"),"Пять.")
