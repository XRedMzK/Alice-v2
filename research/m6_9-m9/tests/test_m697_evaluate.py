from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts import m697_evaluate as evaluation
from scripts import m697_holdout as holdout
from training.m691_data import BindingCase
from training.m69_grounding import _MISSING, score_answer


SETTINGS = {'bootstrap_replicates': 50, 'bootstrap_seed': 697041, 'ni_alpha_one_sided': .05}


def _observation(group, language, view, facts, slot, *, text=None, value_tokens=(17,)):
    key = '.missing' if view == 'absent' else facts[slot][0]
    position = None if view == 'absent' else slot
    answer = dict(facts).get(key, _MISSING[language])
    case = BindingCase(f'{group}-{view}-{slot}', group, 'dev', language, view, 'shared_name', key, facts,
                       None, f'ask {key}', answer, view, slot, position, 0, str(facts), None)
    generated = answer if text is None else text
    return {**asdict(case), 'text': generated, 'score': score_answer(case, generated),
            'reference_token_ids': [*value_tokens, 2], 'stop_reason': 'eos'}


def test_canonical_dev_separates_record_counts_bpe_and_inventory_attribution():
    rows = []
    facts = (('Мария', 'лён'), ('Марина', 'кофе'), ('Ольга', 'лист'), ('Вера', 'снег'))
    meta = {}
    for view, count in evaluation.VIEWS.items():
        group = f'g-{count}'
        meta[group] = {'language': 'ru', 'key_kind': 'shared_name', 'key_novel': True, 'value_novel': True,
                       'similar_keys': True, 'composite_values': False, 'bpe_bin': 'multi',
                       'diagnostic_subset': 'combined', 'canonical_records': count}
        rows.extend((_observation(group, 'ru', view, facts[:count], 0, value_tokens=(17, 18)),
                     _observation(group, 'ru', view, facts[:count], 1, text='алюминий' if count == 4 else None),
                     _observation(group, 'ru', 'absent', facts[:count], 0)))
    result = evaluation.grounding_summary(rows, SETTINGS, {'values': {'ru': {'алюминий'}}}, meta)
    scores = result['rates']
    assert scores['key_swap/both_full']['count'] == scores['multi/3_verified/both_full']['count'] == 1
    assert scores[evaluation.PRIMARY]['total'] == 1 and scores[evaluation.PRIMARY]['count'] == 0
    assert scores['critical/combined/4_verified/both_full']['count'] == 0
    assert scores['critical/ru_novel_simple/4_verified/both_full']['total'] == 1
    assert scores['slice/answer_bpe/2/4_verified/full_answer']['accuracy'] == 1
    assert scores['slice/answer_bpe/1/4_verified/full_answer']['accuracy'] == 0
    assert scores['category/absent/absence']['accuracy'] == 1
    assert scores['attribution/out_of_context_value']['count'] == 1
    assert scores['attribution/wrong_neighbor']['count'] == 0
    assert result['inventory_hits']['affected_group_ids'] == ['g-4']
    assert result['canary_evidence']['status'] == 'UNASSESSED_NO_CONTROLLED_EXPOSURE'


def test_supplemental_four_pairs_only_augment_critical_counts():
    facts = (('Мария', 'лён'), ('Марина', 'кофе'), ('Ольга', 'лист'), ('Вера', 'снег'))
    primary, supplement = 'primary', 'supplement'
    values = {'language': 'ru', 'key_kind': 'shared_name', 'key_novel': True, 'value_novel': True,
              'similar_keys': True, 'composite_values': False, 'bpe_bin': 'one', 'diagnostic_subset': 'combined'}
    meta = {primary: {**values, 'canonical_records': 4}, supplement: {**values, 'canonical_records': 2}}
    rows = [_observation(primary, 'ru', 'absent', facts, 0), _observation(supplement, 'ru', 'absent', facts[:2], 0)]
    for slot in (0, 1):
        rows.extend((_observation(primary, 'ru', '4_verified', facts, slot),
                     _observation(supplement, 'ru', 'base', facts[:2], slot),
                     _observation(supplement, 'ru', '4_verified', facts, slot, text='Unknown')))
    result = evaluation.grounding_summary(rows, SETTINGS, {'values': {}}, meta)
    assert result['rates'][evaluation.PRIMARY]['count'] == result['rates'][evaluation.PRIMARY]['total'] == 1
    critical = result['rates'][evaluation.critical_metric('combined')]
    assert critical['count'] == 1 and critical['total'] == 2
    assert evaluation._expected_pair_views('dev', meta[supplement]) == {'base', '4_verified'}
    assert evaluation._expected_pair_views('dev', {**meta[supplement], 'diagnostic_subset': 'control',
                                                    'value_novel': False}) == {'base'}
    assert evaluation._expected_pair_views('holdout', meta[supplement]) == set(evaluation.VIEWS)
    assert result['inventory_hits']['observed_generations'] == 8


def test_paired_ni_uses_matching_group_ids_and_factorial_interaction():
    config = {'evaluation': SETTINGS, 'selection': {'four_record_noninferiority_margin': .05}}

    def result(flags):
        rows = {f'g{i}': [flag, 1] for i, flag in enumerate(flags)}
        return {'panel': {'sha256': 'same'}, 'grounding': {
            'strata': {key: 'en|names' for key in rows}, 'cluster_counts': {
                metric: rows for metric in evaluation._pair_metrics()}}}

    arms = {arm: result(flags) for arm, flags in zip('ABCD', ([0, 0], [0, 1], [1, 0], [1, 1]), strict=True)}
    contrast = evaluation.compare_paired(config, arms['C'], arms['D'])[evaluation.PRIMARY]
    assert contrast['discordant_group_ids'] == {'trial_only': ['g1'], 'baseline_only': []}
    assert contrast['proportion_difference'] == .5 and contrast['mcnemar_exact_two_sided_p'] == 1
    combined = evaluation.factorial_grounding(config, arms)['metrics'][evaluation.PRIMARY]['contrasts']
    assert combined['hard_stream_main_effect']['delta'] == .5
    assert combined['reference_kl_main_effect']['delta'] == .5
    assert combined['interaction']['delta'] == 0
    different = {**arms['D'], 'panel': {'sha256': 'different'}}
    with pytest.raises(ValueError, match='identical frozen panel'):
        evaluation.compare_paired(config, arms['C'], different)


def test_holdout_readout_rejects_unverified_endpoint_before_building_cases(monkeypatch):
    monkeypatch.setattr(evaluation, '_frozen_panel', lambda *args: pytest.fail('Holdout data opened before lock'))
    with pytest.raises(ValueError, match='verified endpoint lock'):
        evaluation.readout(None, None, None, None, None, split='holdout')
    with pytest.raises(ValueError, match='verified endpoint lock'):
        evaluation.evaluation_cases('holdout', None, (), frozen=None)


def test_sealed_fixture_reconstructs_exact_cases_and_panel_identity(monkeypatch, tmp_path):
    from alice.native.tokenizer import NativeTokenizer
    from training.m68_evaluation import ROOT

    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    records = (('Ada', 'ship'), ('Eve', 'arch'))
    cases = [evaluation.case_from_row(_observation('g', 'en', view, records, slot))
             for view, slot in (('base', 0), ('base', 1), ('absent', 0))]
    metadata = {'g': {'facts': records, 'canonical_records': 2, 'diagnostic_subset': 'control', 'language': 'en'}}
    expected = evaluation._validate_panel('dev', tokenizer, cases, metadata)
    monkeypatch.setattr(evaluation, '_panel', lambda *args: expected)

    def pin_for(path):
        payload = Path(path).read_bytes()
        return {'path': str(path), 'bytes': len(payload), 'sha256': sha256(payload).hexdigest()}

    monkeypatch.setattr(evaluation, 'ref', pin_for)
    monkeypatch.setattr(evaluation, 'checked_ref', lambda pin: Path(pin['path']))
    pin = evaluation.persist_panel('dev', tokenizer, [11, 22, 33], tmp_path / 'input.json')
    monkeypatch.setattr(evaluation, '_panel', lambda *args: pytest.fail('Sealed data unexpectedly rebuilt'))
    restored = evaluation._frozen_panel('dev', tokenizer, [11, 22, 33], pin)
    assert restored[0] == tuple(cases) and restored[-1] == pin
    with pytest.raises(ValueError, match='differs from the frozen protocol'):
        evaluation._frozen_panel('dev', tokenizer, [11, 22, 33], {**pin, 'sha256': 'wrong'})


def test_lock_requires_full_matrix_and_matches_inventories_within_stream(monkeypatch, tmp_path):
    monkeypatch.setattr(holdout, 'ref', lambda path: str(path))
    monkeypatch.setattr(holdout, 'checked_ref', Path)

    def write(path, data):
        path.write_text(json.dumps(data))
        return str(path)

    source, freeze, seeds = {'source': 'pin'}, {'freeze': 'pin'}, [11, 22, 33]
    config = {'source': source, 'training': {'seeds': seeds}}
    source_dev = write(tmp_path / 'dev.json', {'split': 'dev'})
    write(tmp_path / 'receipt.json', {'kind': 'alice.m697.source-dev.v1', 'source': source, 'freeze': freeze})
    endpoints = {}
    for seed in seeds:
        for arm in 'ABCD':
            name = f'{arm}-{seed}'
            stream = 'hard' if arm in 'BD' else 'original'
            checkpoint = str(tmp_path / f'{name}.pt')
            inventory = write(tmp_path / f'{name}-inventory.json', {'values': [stream]})
            receipt = write(tmp_path / f'{name}-receipt.json', {
                'status': 'PASS', 'source': source, 'freeze': freeze, 'arm': arm, 'seed': seed,
                'checkpoints': {'1024': checkpoint}, 'inventories': {'1024': inventory}})
            endpoints[name] = {'arm': arm, 'seed': seed, 'step': 1024, 'checkpoint': checkpoint,
                               'inventory': inventory, 'receipt': receipt}
    selection = {'kind': 'alice.m697.selection.v1', 'status': 'PASS', 'freeze': freeze, 'source': source,
                 'source_dev': source_dev, 'finalist': 'D', 'common_step': 1024, 'seeds': seeds,
                 'planned_seeds': seeds, 'matrix_status': 'PASS', 'endpoints': endpoints}
    path = tmp_path / 'selection.json'
    assert holdout.verify_selection(write(path, selection), config, freeze)[0] == selection
    with pytest.raises(ValueError, match='full frozen 1024-step'):
        holdout.verify_selection(write(path, {**selection, 'common_step': 512}), config, freeze)
    write(tmp_path / 'D-11-inventory.json', {'values': ['different']})
    with pytest.raises(ValueError, match='hard inventory differs'):
        holdout.verify_selection(write(path, selection), config, freeze)
