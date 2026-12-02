from dataclasses import replace
from pathlib import Path

import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts.m698_holdout import require_eligibility
from scripts.m698_select import choose_size, diagnostic_order
from training.m691_protocol import checked_ref, read
from training.m697_training import ground_steps
from training.m698_protocol import load_config
from training.m698_training import paired_packets, verify_value_only


def test_lexical_arm_preserves_real_frozen_layout_and_targets():
    config, legacy, _ = load_config()
    ancestor = read(Path(config['training']['baseline_freeze']))
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    for seed in config['training']['seeds']:
        schedule = ancestor['schedules'][str(seed)]['grounding']['hard']['records']
        base = ground_steps(legacy, tokenizer, seed, 'hard')
        change = paired_packets(legacy, tokenizer, seed, schedule)
        old, before, _ = next(base)
        event, after, _ = next(change)
        assert event['targets'] == old['targets'] and event['d0_suite_sha256'] == old['suite_sha256']
        assert event['prompt_token_length_deltas'] == [0] * 14
        assert event['changed_fact_occurrences'] > 0
        with pytest.raises(ValueError, match='layout'):
            verify_value_only(tokenizer, before, (replace(after[0], query_key='modified'), *after[1:]))


def test_language_failure_cannot_win_diagnostic_ranking_over_language_pass():
    good = {'eligible': False, 'arm': 'D0', 'statuses': {'language': 'PASS', 'reload': 'PASS'},
            'rank': [.2, .2, .08, .02]}
    bad = {'eligible': False, 'arm': 'D1', 'statuses': {'language': 'FAIL', 'reload': 'PASS'},
           'rank': [-.1, -.1, 0, .06]}
    assert min((bad, good), key=diagnostic_order) == good


def test_diagnostic_candidate_does_not_authorize_holdout():
    with pytest.raises(ValueError, match='stays closed'):
        require_eligibility({'kind': 'alice.m698.selection.v1', 'status': 'PASS', 'execution': 'PASS',
                             'selected': 'D1', 'selection_type': 'diagnostic_candidate', 'promotion': 'FAIL_DEV_GATE',
                             'holdout_status': 'CLOSED_DEV_GATE', 'by_arm': {'D1': {'eligible': False}}})


def test_power_uses_worst_seed_and_selects_an_immutable_larger_cohort():
    config, _, _ = load_config()
    outcomes = {'69411': {'groups': 100, 'counts': {'trial_only': 6, 'baseline_only': 2}},
                '69423': {'groups': 100, 'counts': {'trial_only': 10, 'baseline_only': 6}}}
    rule = choose_size(config, outcomes)
    assert rule['design_discordance'] == .16 and rule['size'] == 1024 and rule['meets_target']
