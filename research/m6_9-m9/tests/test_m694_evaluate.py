from dataclasses import asdict

import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts import m694_evaluate as evaluation
from training.m691_protocol import ROOT
from training.m694_data import build_cases, build_extra_cases, evaluation_metadata
from training.m69_grounding import _words, score_answer


@pytest.fixture(scope='module')
def dev():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    return build_cases('dev', tokenizer), build_extra_cases('dev', tokenizer), evaluation_metadata('dev', tokenizer)


def _observed(cases):
    return [{**asdict(case), 'text': case.answer, 'stop_reason': 'eos', 'score': score_answer(case, case.answer),
             'teacher': {'correct': {'mean_logp': -.5}, 'wrong': {'mean_logp': -1.5}} if case.view == 'base' else None}
            for case in cases]


def test_full_panel_scores_swaps_rebinding_and_extra_sizes(dev):
    cases, extras, novelty = dev
    result = evaluation._summarize_rows(_observed(cases), _observed(extras),
                                        {'bootstrap_replicates': 50, 'bootstrap_seed': 694041},
                                        base_only=False, novelty=novelty,
                                        train_keys={}, train_bindings={}, train_values={})
    assert result['groups'] == 64
    for metric in ('key_swap/both_full', 'key_swap/correct_change', 'category/absent/absence',
                   'counterfactual/value_swap/both_full_after', 'counterfactual/reordered/both_full_before_and_after',
                   'multi/3_verified/both_full', 'multi/4_verified/both_full'):
        assert result['rates'][metric]['count'] == result['rates'][metric]['total'] == 64
    assert result['rates']['slice/condition/familiar_rebinding/both_full']['accuracy'] == 1
    assert result['rates']['key_swap/wrong_neighbor']['count'] == 0
    assert result['teacher']['slots']['m1']['mean'] == result['teacher']['slots']['m2']['mean'] == 1


def test_base_only_keeps_both_questions_and_refusal(dev):
    cases, _, novelty = dev
    rows = _observed(case for case in cases if case.view in ('base', 'absent'))
    wrong = next(row for row in rows if row['view'] == 'base' and row['key_slot'] == 1)
    wrong['text'] = next(value for key, value in wrong['facts'] if key != wrong['query_key'])
    wrong['score']['full_answer_correct'] = False
    wrong['score']['wrong_key_value'] = True
    result = evaluation._summarize_rows(rows, [], {'bootstrap_replicates': 50, 'bootstrap_seed': 694041},
                                        base_only=True, novelty=novelty,
                                        train_keys={}, train_bindings={}, train_values={})
    assert result['cases'] == 192
    assert result['rates']['key_swap/both_full']['count'] == 63
    assert result['rates']['key_swap/correct_change']['count'] == 63
    assert result['rates']['key_swap/wrong_neighbor']['count'] == 1
    assert result['rates']['category/absent/absence']['count'] == 64


def test_leakage_excludes_visible_archive_and_longer_active_values():
    row = {'facts': (('K1', 'silver bell'),), 'distractor_value': 'bronze drum', 'text': 'Silver bell'}
    values = {_words(value) for value in ('silver', 'silver bell', 'bronze drum', 'gold ring')}
    assert not evaluation._train_leakage(row, values, leading=True)
    assert not evaluation._train_leakage({**row, 'text': 'Bronze drum.'}, values)
    assert evaluation._train_leakage({**row, 'text': 'Gold ring.'}, values)
    assert evaluation._train_leakage({**row, 'text': 'Gold ring is the value.'}, values, leading=True)


def test_selection_requires_second_seed_when_triggered(monkeypatch):
    freeze = {'path': 'freeze'}
    endpoints = {arm: {'path': arm} for arm in ('A', 'B')}
    selected = {'status': 'PASS', 'freeze': freeze, 'endpoints': endpoints, 'replication_required': True}
    with pytest.raises(ValueError, match='second seed'):
        evaluation._endpoint_receipts(freeze, selected, endpoints)

    endpoints['B_repeat'] = {'path': 'B_repeat'}
    monkeypatch.setattr(evaluation, 'checked_ref', lambda pin: pin['path'])
    monkeypatch.setattr(evaluation, 'read', lambda path: {'status': 'PASS', 'freeze': freeze, 'seed': 69411,
                                                        'arm': path.split('_')[0], 'endpoint': {'path': 'endpoint'},
                                                        'train_inventory': {'path': 'inventory'}})
    with pytest.raises(ValueError, match='different optimizer seed'):
        evaluation._endpoint_receipts(freeze, selected, endpoints)
