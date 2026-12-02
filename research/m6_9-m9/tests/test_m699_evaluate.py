"""Deterministic checks of the new evaluation geometry and summary semantics."""

from dataclasses import asdict
from pathlib import Path

import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts import m699_evaluate as evaluator
from training.m68_data import encode_document
from training.m697_data import TRAINING_SEEDS
from training.m699_panels import COUNTERFACTUALS, M698, build_panel, held_recipe, isolation_audit, validate_geometry
from training.m69_grounding import score_answer


@pytest.fixture(scope='module')
def fixture():
    if not (M698/'final-v1.json').is_file():
        pytest.skip('Independent experiment fixtures require the frozen M6.9.8 receipts')
    tokenizer = NativeTokenizer('models/m3_tokenizer/tokenizer.json')
    cases, metadata = build_panel('dev', tokenizer)
    return tokenizer, cases, metadata


def test_independent_cells_and_interventions(fixture):
    tokenizer, cases, meta = fixture
    validate_geometry(cases, meta, tokenizer)
    audit = isolation_audit(tokenizer)
    assert len(meta) == 512 and len(cases) == 2410
    assert audit['allocation']['ru'][1]['selected_fresh_simple_types'] == 12
    assert audit['prior_dev_prompt_overlap'] == audit['prior_dev_binding_overlap'] == 0
    assert audit['near_absent_groups'] == 256 and audit['familiar_rebinding_groups'] == 48
    focal_pair = evaluator._group_views([asdict(case) for case in cases])
    assert sum(len(group['4_verified']) == 2 for group in focal_pair.values()) == 512
    assert sum(set(COUNTERFACTUALS) <= set(group) for group in focal_pair.values()) == 64
    group = next(group for group in focal_pair.values() if 'value_swap' in group)
    assert group['4_verified'][0]['answer'] == group['neighbor_mutation'][0]['answer'] == group['reordered'][0]['answer']
    assert group['4_verified'][1]['answer'] == group['value_swap'][0]['answer']
    assert group['4_verified'][0]['position'] == 3 - group['reordered'][0]['position']


def test_held_auth_guard_precedes_any_file_access(monkeypatch):
    def fail_read(*_args, **_kwargs):
        raise AssertionError('Unready holdout path accessed')
    monkeypatch.setattr(evaluator, 'checked_ref', fail_read)
    recipe = held_recipe({'groups': 1024, 'cases_file': {'path': 'never.json'}}, 2048, [])
    assert recipe['extension_groups'] == 1024
    with pytest.raises(ValueError, match='lock'):
        evaluator.materialize_held(recipe, None, TRAINING_SEEDS, Path('never'))
    with pytest.raises(ValueError, match='lock'):
        evaluator.evaluation_cases('holdout', None, TRAINING_SEEDS, frozen={'cases_file': 'never.json'})
    with pytest.raises(ValueError, match='lock'):
        evaluator.readout(None, None, 'never', {}, None, split='holdout', frozen={})


def test_scoring_does_not_conflate_absent_wrong_neighbor_or_repeats(fixture):
    tokenizer, cases, meta = fixture
    chosen_groups = sorted(meta)[:2]
    chosen = [case for case in cases if case.group_id in chosen_groups]
    inventory = {'values': {'ru': [], 'en': []}}
    rows = []
    for case in chosen:
        predicted = case.answer
        if case.view == 'absent':
            predicted = case.facts[0][1]
        if case.view == '4_verified' and case.key_slot == 0:
            predicted = 'impossible wax alphabet'
        doc = encode_document(tokenizer, case.messages)
        rows.append({**asdict(case), 'score': score_answer(case, predicted), 'text': predicted,
                     'stop_reason': 'eos', 'reference_token_ids': doc['labels'][doc['prompt_tokens']-1:].tolist(),
                     'token_ids': [*tokenizer.encode_user_text(predicted), tokenizer.eos_token_id]})
    settings = {'bootstrap_replicates': 16, 'bootstrap_seed': 699}
    data = evaluator.grounding_summary(rows, settings, inventory, {group: meta[group] for group in chosen_groups})
    rates = data['rates']
    assert rates['binding/absent/wrong_neighbor']['count'] == 2
    assert rates['binding/absent/correct_refusal']['count'] == 0
    assert rates['binding/4/wrong_neighbor']['count'] == 0
    assert rates['binding/all/first_token_error']['count'] == 4
    assert rates['binding/all/recurrent_out_of_context']['count'] == 2
    assert data['recurrent_errors']['distinct_values'] == 1
    assert data['inventory_hits']['observed_events'] == 0
