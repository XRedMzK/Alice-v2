"""Frozen recall data and causal contrasts for the M6.9.3 gate."""

from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m68_data import encode_document
from training.m691_metrics import score_panel
from training.m693_data import audit_splits, build_cases, build_extra_cases
from training.m69_grounding import score_answer


@pytest.fixture(scope='module')
def tokenizer():
    return NativeTokenizer(Path(__file__).resolve().parents[1] / 'models/m3_tokenizer/tokenizer.json')


def test_level_1_and_2_share_targets_but_only_dual_queries_share_facts(tokenizer):
    single = build_cases('train', 1, tokenizer)
    dual = build_cases('train', 2, tokenizer)
    assert len(single) == len(dual) == 32
    assert Counter(row.language for row in dual) == {'ru': 16, 'en': 16}
    assert Counter((row.language, row.key_slot, row.position) for row in dual) == {
        (language, slot, position): 4
        for language in ('ru', 'en') for slot in range(2) for position in range(2)
    }
    for reduced, complete in zip(single, dual, strict=True):
        assert reduced.query_key == complete.query_key and reduced.answer == complete.answer
        assert reduced.facts == ((complete.query_key, complete.value),)
    for a, b in zip(dual[::2], dual[1::2], strict=True):
        assert a.group_id == b.group_id and a.context == b.context and a.facts == b.facts
        assert a.prompt != b.prompt
        for left, right in ((a.query_key, b.query_key), (a.value, b.value)):
            x, y = map(tokenizer.encode_user_text, (left, right))
            assert len(x) == len(y) and set(x).isdisjoint(y)
        pa, pb = [encode_document(tokenizer, row.messages) for row in (a, b)]
        assert pa['prompt_tokens'] == pb['prompt_tokens']
        assert pa['response_tokens'] == pb['response_tokens']
        assert int((pa['labels'][:pa['prompt_tokens']-1] != -100).sum()) == 0


def test_level_3_keeps_dual_base_and_full_scoring_contract(tokenizer):
    dual = build_cases('holdout', 2, tokenizer)
    cases = build_cases('holdout', 3, tokenizer)
    assert [r for r in cases if r.view == 'base'] == list(dual)
    assert len(cases) == 64 * 12
    for start in range(0, len(cases), 12):
        group = cases[start:start + 12]
        base = group[0]
        absent, = [row for row in group if row.category == 'absent']
        assert absent.context == base.context and absent.facts == base.facts and absent.position is None
        assert absent.query_key not in dict(base.facts)
        a, b = [row for row in group if row.category == 'distractor']
        assert a.context == b.context and a.archive_key == b.archive_key
    rows = [{**asdict(row), 'text': row.answer, 'score': score_answer(row, row.answer), 'stop_reason': 'eos'}
            for row in cases]
    summary = score_panel(rows, replicates=10)
    assert summary['rates']['key_swap/both_full']['count'] == 64
    assert summary['rates']['neighbor_mutation/correct_invariance']['count'] == 64
    assert summary['rates']['key_swap/wrong_neighbor']['count'] == 0
    extra = build_extra_cases('holdout', tokenizer)
    assert Counter(len(case.facts) for case in extra) == {3: 128, 4: 128}
    assert all(case.value == case.answer for case in extra)


def test_audit_and_fixed_learnability_hashes(tokenizer):
    audit = audit_splits(tokenizer)
    assert audit['cross_split_binding_overlap_including_archives'] == 0
    assert audit['m693_train_holdout_literal_value_overlap'] == 0
    assert len(audit['prior_splits_audited']) == 10
    assert audit['splits']['train']['level_1']['sha256'] == '10178493651566d054a9576f4674a8195b497644f58d91fbf68c65742ff9dd98'
    assert audit['splits']['train']['level_2']['sha256'] == '0bf5d89400acb2fb6b74957fdf7d99d370f5831e60ff90e01e9dfacd6098cd39'
