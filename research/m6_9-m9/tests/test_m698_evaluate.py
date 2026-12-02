from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts import m698_evaluate as evaluation
from training.m691_data import BindingCase
from training.m69_grounding import _MISSING, score_answer


SETTINGS = {'bootstrap_replicates': 96, 'bootstrap_seed': 698041, 'ni_alpha_one_sided': .05}
FACTS = (('Мария', 'тег'), ('Марина', 'тон'), ('Ольга', 'льняная лента'), ('Вера', 'старый гребень'))


def _metadata(group, records, block):
    return {'language': 'ru', 'key_kind': 'shared_name', 'key_novel': True, 'value_novel': True,
            'similar_keys': True, 'composite_values': False, 'bpe_bin': 'one',
            'diagnostic_subset': 'combined', 'canonical_records': records, 'value_width': 1,
            'lexical_block': block, 'lexical_types': ['тег', 'тон'],
            'lexical_sampling_stratum': 'ru/1/novel_simple', 'type_condition': 'novel_simple'}


def _observation(group, view, facts, slot, text=None):
    key = '.missing' if view == 'absent' else facts[slot][0]
    position = None if view == 'absent' else slot
    answer = dict(facts).get(key, _MISSING['ru'])
    case = BindingCase(f'{group}-{view}-{slot}', group, 'dev', 'ru', view, 'shared_name', key, facts,
                       None, f'ask {key}', answer, view, slot, position, 0, str(facts), None)
    generated = answer if text is None else text
    return {**asdict(case), 'text': generated, 'score': score_answer(case, generated),
            'reference_token_ids': [17, 2], 'stop_reason': 'eos'}


def test_lexical_blocks_and_contexts_have_separate_resampling():
    meta = {f'g{i}': _metadata(f'g{i}', 4, block) for i, block in enumerate(('a', 'a', 'b', 'b'))}
    draw = evaluation.LexicalIntervals(meta, 256, 19)
    result = draw.summarize({'score': {f'g{i}': [i < 2, 1] for i in range(4)}})['score']
    assert result['accuracy'] == .5 and result['lexical_blocks'] == 2
    assert result['ci95'] == [0, 1]
    assert np.array_equal(draw.context.sum(axis=1), np.full(256, 4))
    assert np.array_equal(draw.lexical.sum(axis=1), np.full(256, 4))
    repeated = evaluation.LexicalIntervals(meta, 256, 19)
    assert np.array_equal(draw.lexical, repeated.lexical)
    assert draw.summarize({'one_block': {'g0': [1, 1], 'g1': [1, 1]}})['one_block']['ci95'] is None


def test_inventory_and_recurrence_are_separate_and_four_record_supplements_stay_secondary():
    meta = {'g-main': _metadata('g-main', 4, 'type-a'), 'g-extra': _metadata('g-extra', 2, 'type-a')}
    rows = [_observation('g-main', 'absent', FACTS, 0),
            _observation('g-extra', 'absent', FACTS[:2], 0)]
    for slot in (0, 1):
        error = 'коралл' if slot == 0 else None
        rows.extend((_observation('g-main', '4_verified', FACTS, slot, text=error),
                     _observation('g-extra', 'base', FACTS[:2], slot),
                     _observation('g-extra', '4_verified', FACTS, slot, text=error)))
    summary = evaluation.grounding_summary(rows, SETTINGS, {'values': {'ru': {'тон'}}}, meta)
    rates = summary['rates']
    assert rates[evaluation.PRIMARY]['count'] == 0 and rates[evaluation.PRIMARY]['total'] == 1
    assert rates['critical/combined/4_verified/both_full']['total'] == 2
    assert rates['lexical/ru/1/novel_simple/4_verified/both_full']['total'] == 2
    assert summary['inventory_hits']['observed_events'] == 0
    assert summary['recurrent_errors']['distinct_values'] == 1
    assert summary['recurrent_errors']['values'][0]['group_ids'] == ['g-extra', 'g-main']


def test_repeated_outputs_in_one_group_are_not_recurrence():
    tags = {'out_of_context_value': True, 'normalized_value': ['лист']}
    repeated = [{'attribution': tags, 'inventory_hit_legacy_leading': True, 'group_id': 'g',
                 'language': 'ru', 'case_id': name} for name in ('first', 'second')]
    assert evaluation.repeated_errors(repeated)['distinct_values'] == 0


def test_paired_exact_comparison_includes_lexical_context_interval():
    config = {'evaluation': SETTINGS, 'selection': {'four_record_noninferiority_margin': .05}}
    meta = {f'g{i}': _metadata(f'g{i}', 4, f'pair{i//2}') for i in range(4)}

    def result(flags, panel='same'):
        rows = {f'g{i}': [flag, 1] for i, flag in enumerate(flags)}
        return {'panel': {'sha256': panel}, 'grounding': {'lexical_clusters': meta,
                                                          'cluster_counts': {evaluation.PRIMARY: rows}}}

    comparison = evaluation.compare_paired(config, result([0, 0, 0, 0]), result([1, 1, 0, 0]))[evaluation.PRIMARY]
    assert comparison['counts']['trial_only'] == 2
    assert comparison['proportion_difference'] == .5
    assert comparison['lexical_blocks'] == 2
    assert comparison['lexical_context_ci95'] == [0, 1]
    with pytest.raises(ValueError, match='identical sealed contexts'):
        evaluation.compare_paired(config, result([0, 0, 0, 0]), result([1, 1, 0, 0], 'other'))


def test_holdout_rejects_reading_before_lock(monkeypatch):
    monkeypatch.setattr(evaluation, '_frozen_panel', lambda *args: pytest.fail('Held file opened'))
    with pytest.raises(ValueError, match='eligible development lock'):
        evaluation.readout(None, None, None, None, None, split='holdout')
    with pytest.raises(ValueError, match='eligible development lock'):
        evaluation.evaluation_cases('holdout', None, (), frozen=None)


def test_sealed_cases_and_natural_prompts_round_trip(monkeypatch, tmp_path):
    from alice.native.tokenizer import NativeTokenizer
    from training.m68_evaluation import ROOT
    from training.m698_natural import audit_natural

    tokenizer = NativeTokenizer(ROOT/'models/m3_tokenizer/tokenizer.json')
    cases = tuple(evaluation.case_from_row(_observation('g', view, FACTS[:2], slot))
                  for view, slot in (('base', 0), ('base', 1), ('absent', 0)))
    meta = {'g': {**_metadata('g', 2, 'pair-a'), 'diagnostic_subset': 'control', 'value_novel': False}}
    monkeypatch.setattr(evaluation, 'build_panel', lambda *args, **kwargs: (cases, meta))

    def pointer(path):
        data = Path(path).read_bytes()
        return {'path': str(path), 'bytes': len(data), 'sha256': sha256(data).hexdigest()}

    monkeypatch.setattr(evaluation, 'ref', pointer)
    monkeypatch.setattr(evaluation, 'checked_ref', lambda pin: Path(pin['path']))
    seal = evaluation.persist_panel('dev', tokenizer, [1, 2, 3], tmp_path/'panel.json')
    monkeypatch.setattr(evaluation, 'build_panel', lambda *args, **kwargs: pytest.fail('Panel rebuilt'))
    resolved = evaluation._frozen_panel('dev', tokenizer, [1, 2, 3], seal)
    assert resolved[0] == cases and resolved[-1] == seal
    assert seal['generation_prompts'] == 64
    assert audit_natural(tokenizer)['holdout']['generation']['cases'] == 64
    with pytest.raises(ValueError, match='differs from the frozen protocol'):
        evaluation._frozen_panel('dev', tokenizer, [1, 2, 3], {**seal, 'sha256': 'tampered'})
