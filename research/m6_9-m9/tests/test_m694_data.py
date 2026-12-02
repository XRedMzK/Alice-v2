"""Data regressions for exact matched supervision and streaming independence."""

from collections import Counter, defaultdict
from dataclasses import asdict

import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m691_metrics import score_panel
from training.m694_data import (
    EVAL_GROUPS, TrainingStream, audit_splits, build_cases, build_extra_cases, evaluation_metadata,
)
from training.m69_grounding import score_answer


@pytest.fixture(scope='module')
def tokenizer():
    return NativeTokenizer('models/m3_tokenizer/tokenizer.json')


def test_stream_packets_match_geometry_and_supervision(tokenizer):
    stream = TrainingStream(tokenizer)
    independent = TrainingStream(tokenizer)
    views = set()
    for step in range(10):
        fixed, fresh = stream.packet(step)
        assert (fixed, fresh) == independent.packet(step)
        assert len(fixed) == len(fresh) == 14
        assert {len(case.facts) for case in fixed} == {2, 3, 4}
        assert len({case.group_id for case in fixed}) == len({case.group_id for case in fresh}) == 3
        assert len({case.case_id for case in fixed}) == len({case.case_id for case in fresh}) == 14
        for a, b in zip(fixed, fresh, strict=True):
            assert (a.language, a.key_kind, a.view, a.position) == (b.language, b.key_kind, b.view, b.position)
            assert len(tokenizer.encode_user_text(a.answer)) == len(tokenizer.encode_user_text(b.answer))
        for rows in (fixed, fresh):
            grouped = defaultdict(list)
            for case in rows:
                grouped[case.group_id, case.view].append(case)
                views.add(case.view)
            for first, second in grouped.values():
                assert first.context == second.context and first.facts == second.facts
                assert first.query_key != second.query_key
                if first.view == 'absent':
                    assert first.value is None and second.value is None
                else:
                    assert first.value != second.value
    assert views == {'base', 'absent', 'distractor', 'reordered', 'value_swap', 'neighbor_mutation', 'expanded'}
    with pytest.raises(ValueError, match='successive'):
        stream.packet(0)


def test_training_diversity_and_frozen_split_isolation(tokenizer):
    report = audit_splits(tokenizer, steps=256)
    assert report['A']['groups'] == report['fixed_catalog_groups'] == 256
    assert report['B']['groups'] == 768
    assert report['A']['presentation_histogram'] == {3: 256}
    assert report['B']['presentation_histogram'] == {1: 768}
    assert report['A']['supervised_targets'] == report['B']['supervised_targets']
    assert report['A']['shapes'] == report['B']['shapes']
    assert report['base_position_counts']['A'] == report['base_position_counts']['B']
    for count in (2, 3, 4):
        positions = [report['base_position_counts']['A'][f'{count}/{position}'] for position in range(count)]
        assert max(positions) - min(positions) <= 3
    assert report['train_observed_concrete_bindings']['B'] > report['train_observed_concrete_bindings']['A']
    assert not any(report['dev_holdout_overlap'].values())
    assert not any(report['training_evaluation_overlap'].values())
    for row in report['eval'].values():
        assert all(row['conditions'][kind] > 0 for kind in ('novel_key', 'novel_value', 'novel_binding', 'familiar_rebinding'))


def test_eval_panels_preserve_base_and_intervention_contracts(tokenizer):
    for split, size in EVAL_GROUPS.items():
        cases = build_cases(split, tokenizer)
        extras = build_extra_cases(split, tokenizer)
        spec = evaluation_metadata(split, tokenizer)
        assert len(cases) == size * 12
        assert len(extras) == size * 4
        assert set(spec) == {case.group_id for case in cases}
        assert Counter((meta['language'], meta['key_kind']) for meta in spec.values()) == {
            (lang, kind): size // 4 for lang in ('ru', 'en') for kind in ('shared_name', 'opaque_identifier')}
        assert Counter(len(case.facts) for case in extras) == {3: size * 2, 4: size * 2}
        synthetic = ({**asdict(case), 'text': case.answer, 'stop_reason': 'eos', 'score': score_answer(case, case.answer)}
                     for case in cases)
        panel = score_panel(synthetic, replicates=10)
        for metric in ('key_swap/both_full', 'key_swap/correct_change', 'neighbor_mutation/correct_invariance',
                       'reordered/both_full', 'category/absent/absence'):
            assert panel['rates'][metric]['accuracy'] == 1.0
