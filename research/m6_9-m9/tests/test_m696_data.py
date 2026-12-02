from collections import Counter, defaultdict
from pathlib import Path
import re

import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m696_data import (
    audit,
    build_cases,
    build_extra_cases,
    canary_audit,
    canary_cases,
    canary_metadata,
    canary_training_packets,
    evaluation_metadata,
    sampling_power,
)
from training.m69_grounding import score_answer


@pytest.fixture(scope='module')
def tokenizer():
    return NativeTokenizer(Path('models/m3_tokenizer/tokenizer.json'))


def test_grounding_holdout_is_disjoint_and_balanced(tokenizer):
    report = audit(tokenizer)
    assert report['dev']['groups'] == 64 and report['holdout']['groups'] == 256
    assert [report['holdout'][key] for key in ('cases', 'extra_cases')] == [3072, 1024]
    for split in ('dev', 'holdout'):
        assert set(report[split]['strata'].values()) == {report[split]['groups'] // 16}
        assert all(not any(overlap.values()) for overlap in report[split]['overlap'].values())
    assert not any(report['dev_holdout_overlap'].values())
    assert set(report['reserved_fresh_streams']) == {69411, 69423, 69637}
    metadata = evaluation_metadata('holdout', tokenizer)
    assert all((' ' in value) == row['composite_values'] for row in metadata.values() for _, value in row['facts'])
    for row in (*build_cases('holdout', tokenizer), *build_extra_cases('holdout', tokenizer)):
        assert score_answer(row, row.answer)['full_answer_correct']


def test_exact_power_respects_planned_discordance_uncertainty():
    s = sampling_power()
    low, mid, high = s['point_assumptions']
    assert low['exact_two_sided_mcnemar_power_at_groups'] > mid['exact_two_sided_mcnemar_power_at_groups']
    assert mid['exact_two_sided_mcnemar_power_at_groups'] > high['exact_two_sided_mcnemar_power_at_groups']
    assert mid['groups_for_80pct_power_in_grid_step_16'] > s['groups']
    assert 0.01 < s['zero_hit_one_sided_95_upper_per_independent_group'] < 0.02


def test_canary_arm_has_matched_ce_masks_and_disjoint_values(tokenizer):
    checked = canary_audit(tokenizer, updates=8)
    assert checked['target_masks_exactly_matched'] and checked['supervised_targets']['exposed'] == checked['supervised_targets']['control']
    exposed, control = [tuple(canary_training_packets(tokenizer, updates=8, arm=name)) for name in ('exposed', 'control')]
    for left, right in zip(exposed, control, strict=True):
        assert len(left) == len(right) == 16
        assert Counter(row.language for row in left) == {'ru': 8, 'en': 8}
        assert [row.query_key for row in left] == [row.query_key for row in right]
    assert {row.answer for pack in exposed for row in pack}.isdisjoint(row.answer for pack in control for row in pack)
    metadata = canary_metadata(tokenizer)
    assert len(metadata) == 32
    assert all(re.fullmatch(r'XW-[0-9A-F]{10}', item['exposed_value']) for item in metadata.values())


def test_canary_counterfactuals_isolate_requested_facts(tokenizer):
    grouped = defaultdict(dict)
    for row in canary_cases(tokenizer):
        grouped[row.group_id][row.view] = row
    for group, meta in canary_metadata(tokenizer).items():
        rows = grouped[group]
        old, replacement = rows['canary_present'], rows['canary_replaced']
        changed = {key for key, value in replacement.facts if dict(old.facts)[key] != value}
        assert changed == {old.query_key} and replacement.value == meta['replacement']
        assert old.value == meta['exposed_value'] and rows['control_present'].value == meta['unexposed_control']
        absent, negative = rows['canary_absent'], rows['control_unseen']
        assert absent.facts == negative.facts and absent.query_key != negative.query_key
        assert absent.value is negative.value is None
        assert meta['exposed_value'] not in replacement.prompt and meta['exposed_value'] not in absent.prompt
        assert all(score_answer(row, row.answer)['full_answer_correct'] for row in rows.values())
