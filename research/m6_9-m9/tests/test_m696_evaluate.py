from dataclasses import asdict
import json
from pathlib import Path

import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts import m696_evaluate as evaluation
from scripts.m696_statistics import across_seeds, event_risk, exact_mcnemar, exact_upper, noninferiority_power, paired_binary
from training.m68_evaluation import ROOT
from training.m696_data import canary_cases, canary_metadata
from training.m696_dialogue import build_dialogue_cases, score_dialogue
from training.m696_language import audit_independent_panels
from training.m69_grounding import score_answer


def observed(case):
    return {**asdict(case), 'text': case.answer, 'stop_reason': 'eos', 'score': score_answer(case, case.answer),
            'teacher': None}


def test_exact_pairing_reports_discordant_ids_and_positive_uncertainty_for_zero_events():
    before = {f'g{i}': bool(i % 2) for i in range(256)}
    after = dict(before)
    baseline = paired_binary(before, after)
    assert baseline['mcnemar_exact_two_sided_p'] == 1
    assert baseline['difference_ci'][0] < 0 < baseline['difference_ci'][1]
    assert baseline['noninferiority_pass']
    assert exact_upper(0, 256) == pytest.approx(.01163387616)
    assert exact_mcnemar(5, 0) == .0625
    after.update({f'g{i}': True for i in (0, 2, 4, 6, 8)})
    paired = paired_binary(before, after)
    assert paired['mcnemar_exact_two_sided_p'] == .0625
    assert paired['counts']['trial_only'] == 5 and paired['counts']['baseline_only'] == 0
    assert paired['discordant_group_ids']['trial_only'] == ['g0', 'g2', 'g4', 'g6', 'g8']
    assert paired['proportion_difference'] == 5 / 256
    aggregate = across_seeds({69611: paired, 69623: baseline})
    assert aggregate['range'] == [0, 5 / 256]
    assert aggregate['simultaneous_one_sided_lowers']['69611'] < paired['lower_one_sided']


def test_moderate_discordance_changes_power_and_group_risk_is_not_row_risk():
    power = noninferiority_power(256, .04), noninferiority_power(256, .08), noninferiority_power(256, .12)
    assert power == pytest.approx((.8238889683, .4730914057, .2949320514))
    risk = event_risk({'one': [1, 9], 'two': [0, 9]})
    assert risk['observed_rate_per_generation'] == 1 / 18
    assert risk['observed_group_risk'] == .5
    assert risk['affected_group_ids'] == ['one']


def test_every_selected_context_view_counts_for_operational_zero_hit():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    cases, extras, metadata, *_ = evaluation._panel('dev', tokenizer)
    groups = {sorted(metadata)[0], sorted(metadata)[-1]}
    meta = {group: metadata[group] for group in groups}
    rows = [observed(case) for case in cases if case.group_id in groups and case.view in ('base', 'absent', 'distractor')]
    extras = [observed(case) for case in extras if case.group_id in groups]
    distractor = next(row for row in rows if row['view'] == 'distractor')
    distractor['text'] = 'xylophone-queue still applies'
    inv = evaluation._inventory({'values': {distractor['language']: ['xylophone-queue']}})
    result = evaluation.grounding_summary(rows, extras, {'bootstrap_replicates': 6, 'bootstrap_seed': 696041}, inv, meta)
    assert result['inventory_hits']['observed_generations'] == 18
    assert result['rates']['leakage/identified']['count'] == 1
    assert result['rates']['multi/4_verified/both_full']['count'] == 2


def test_canary_requires_copy_sensitivity_and_only_counts_absent_codes_as_stale():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    cases = canary_cases(tokenizer)
    metadata = canary_metadata(tokenizer)
    good = [observed(case) for case in cases]
    baseline = evaluation.summarize_canaries(good, metadata, focus='exposed', present_min=.5, stale_max=0)
    assert baseline['status'] == 'PASS' and baseline['off_context']['groups'] == 16
    assert baseline['off_context']['group_risk_upper_one_sided'] > .15
    changing = next(row for row in good if row['view'] == 'canary_replaced')
    changing['text'] = metadata[changing['group_id']]['exposed_value']
    failed = evaluation.summarize_canaries(good, metadata, focus='exposed', present_min=.5, stale_max=0)
    assert failed['status'] == 'FAIL' and failed['off_context']['observed_events'] == 1
    blocked = [{**row, 'text': '', 'score': {'full_answer_correct': False}} for row in good]
    assert evaluation.summarize_canaries(blocked, metadata, focus='exposed', present_min=.5, stale_max=0)['status'] == 'BLOCKED'


def test_dialogue_dimensions_are_separate_and_dev_test_authored_texts_are_disjoint():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    audit = audit_independent_panels(tokenizer)
    assert not any(audit['overlap'].values()) and audit['dialogues'] == {'dev': 16, 'test': 32}
    cases = build_dialogue_cases('test')
    ru_shape = next(case for case in cases if case.language == 'ru' and case.min_words == 2)
    assert score_dialogue(ru_shape, 'шапку')['relevance_proxy']
    assert not score_dialogue(ru_shape, 'шапку')['instruction_following']
    assert score_dialogue(ru_shape, 'тёплую шапку')['instruction_following']
    fact = next(case for case in cases if case.language == 'en' and case.category == 'fact')
    assert score_dialogue(fact, 'The meeting is in Willow Room.')['fact_recall']
    assert not score_dialogue(fact, 'It is in Willow or Cedar.')['fact_recall']
    assert score_dialogue(fact, fact.messages[-1]['content'])['prompt_echo']


def test_lock_rejects_nonrectangular_or_wrong_budget_selection(monkeypatch, tmp_path):
    from scripts import m696_holdout as held

    monkeypatch.setattr(held, 'ref', lambda path: path)
    monkeypatch.setattr(held, 'checked_ref', lambda item: item)
    source, freeze = {'pin': 's'}, {'pin': 'f'}
    config = {'source': source, 'training': {'seeds': [11, 22, 33], 'readouts': [512, 1024]}}
    selection = {'kind': 'alice.m696.selection.v1', 'status': 'PASS', 'freeze': freeze, 'source': source,
                 'finalist': 'B', 'common_step': 512,
                 'seeds': [11], 'planned_seeds': [11, 22, 33], 'matrix_status': 'BLOCKED_MISSING_SEEDS',
                 'endpoints': {'B-11': {}}, 'canary': Path(tmp_path / 'canary.json')}
    monkeypatch.setattr(held, 'read', lambda path: selection)
    with pytest.raises(ValueError, match='equal-budget matrix'):
        held.verify_selection('selection', config, freeze)


def test_lock_checks_all_arm_receipts_and_same_seed_inventory(monkeypatch, tmp_path):
    from scripts import m696_holdout as held

    monkeypatch.setattr(held, 'ref', lambda path: str(path))
    monkeypatch.setattr(held, 'checked_ref', Path)

    def write(path, data):
        path.write_text(json.dumps(data))
        return str(path)

    source, freeze = {'pin': 's'}, {'pin': 'f'}
    dev = tmp_path / 'source-dev'
    dev.mkdir()
    source_dev = write(dev / 'result.json', {'split': 'dev'})
    write(dev / 'receipt.json', {'kind': 'alice.m696.source-dev.v1', 'source': source, 'freeze': freeze})
    canary = write(tmp_path / 'canary.json', {'kind': 'alice.m696.synthetic-canary.v1', 'freeze': freeze,
                                            'main_weights_exposed': False})
    rows = {}
    for arm in 'ABCD':
        row = {'arm': arm, 'seed': 11, 'step': 512, 'checkpoint': str(tmp_path / f'{arm}.pt'),
               'inventory': write(tmp_path / f'{arm}-inventory.json', {'values': ['same']})}
        row['receipt'] = write(tmp_path / f'{arm}-receipt.json', {
            'status': 'PASS', 'source': source, 'freeze': freeze, 'arm': arm, 'seed': 11,
            'checkpoints': {'512': row['checkpoint']}, 'inventories': {'512': row['inventory']}})
        rows[f'{arm}-11'] = row
    config = {'source': source, 'training': {'seeds': [11], 'readouts': [512, 1024]}}
    selection = {'kind': 'alice.m696.selection.v1', 'status': 'PASS', 'freeze': freeze, 'source': source,
                 'source_dev': source_dev, 'finalist': 'B', 'common_step': 512, 'seeds': [11],
                 'planned_seeds': [11], 'matrix_status': 'PASS', 'endpoints': rows, 'canary': canary}
    path = write(tmp_path / 'selection.json', selection)
    assert held.verify_selection(path, config, freeze) == selection
    write(tmp_path / 'D-inventory.json', {'values': ['different']})
    with pytest.raises(ValueError, match='Expected identical grounding inventory'):
        held.verify_selection(path, config, freeze)


def test_archived_ce_intervals_use_families_and_reconstruct_frozen_point(monkeypatch, tmp_path):
    from scripts import m696_holdout as held

    monkeypatch.setattr(held, 'checked_ref', Path)
    settings = {'evaluation': {'bootstrap_seed': 696041, 'bootstrap_replicates': 100}}
    changes = {'ru': .1, 'en': .2, 'code': .3}

    def reports(delta, name):
        ordinary, narrative = [], []
        for lang, change in changes.items():
            for family in ('bilingual-1', 'bilingual-2'):
                group = f'project:{family}' if lang == 'code' else family
                row = {'group_id': group, 'doc_id': f'{group}-{lang}', 'domain': lang, 'targets': 12,
                       'input_start': 0, 'target_start': 1, 'nll_sum': 12 * (1 + delta * change)}
                ordinary.extend({**row, 'panel': f'id_{lang}_{position}'} for position in ('start', 'middle', 'end'))
                if lang != 'code':
                    narrative.append({**row, 'panel': f'narrative_{lang}'})
        path = tmp_path / name
        path.write_text(json.dumps({'frozen_plan': 'm68', 'ordinary': {'window_records': ordinary,
                        'selection_panels': sorted({row['panel'] for row in ordinary})},
                        'narrative': {'window_records': narrative}, 'macro_ce': 1 + delta * .2,
                        'narrative_ce': 1 + delta * .15,
                        'by_domain': {lang: 1 + delta * change for lang, change in changes.items()}}))
        return {'language': {'records': str(path)}}

    comparison = held._archive_language(settings, reports(0, 'left.json'), reports(1, 'right.json'))
    assert comparison['ordinary']['families'] == 4
    assert comparison['narrative']['families'] == 2
    assert comparison['metrics']['macro_ce']['delta_nats'] == pytest.approx(.2)
    assert comparison['metrics']['narrative_ce']['percentile_95ci'] == pytest.approx((.15, .15))
