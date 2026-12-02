from collections import Counter
from dataclasses import asdict

import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts.m694_evaluate import _summarize_rows
from training.m695_grounding import EVAL_GROUPS, audit, build_cases, build_extra_cases, evaluation_metadata
from training.m69_grounding import score_answer


@pytest.fixture(scope='module')
def tokenizer():
    return NativeTokenizer('models/m3_tokenizer/tokenizer.json')


def test_closed_panels_do_not_intersect_either_fresh_stream_or_previous_suites(tokenizer):
    report = audit(tokenizer)
    assert not any(report['dev_holdout_overlap'].values())
    assert {entry['steps'] for entry in report['reserved_fresh_streams'].values()} == {1024}
    assert {entry['groups'] for entry in report['reserved_fresh_streams'].values()} == {3072}
    for split, group_count in EVAL_GROUPS.items():
        result = report[split]
        assert result['groups'] == group_count
        assert result['cases'] == group_count * 12
        assert result['extra_cases'] == group_count * 4
        assert result['max_prompt_tokens'] + 24 <= 256
        assert not any(count for overlap in result['overlap'].values() for count in overlap.values())


@pytest.mark.parametrize('split', tuple(EVAL_GROUPS))
def test_closed_gold_answers_support_old_pair_metrics(tokenizer, split):
    group_count = EVAL_GROUPS[split]
    rows = build_cases(split, tokenizer)
    extras = build_extra_cases(split, tokenizer)
    metadata = evaluation_metadata(split, tokenizer)
    assert Counter((row['language'], row['key_kind']) for row in metadata.values()) == {
        (language, key_kind): group_count // 4
        for language in ('ru', 'en') for key_kind in ('shared_name', 'opaque_identifier')}

    def predictions(cases):
        return tuple({**asdict(case), 'text': case.answer, 'stop_reason': 'eos',
                      'score': score_answer(case, case.answer), 'teacher': None} for case in cases)

    panel = _summarize_rows(predictions(rows), predictions(extras),
                            {'bootstrap_replicates': 12, 'bootstrap_seed': 695}, base_only=False,
                            novelty=metadata, train_keys={}, train_bindings={}, train_values={})
    for key in ('key_swap/both_full', 'key_swap/correct_change', 'category/absent/absence',
                'multi/3_verified/both_full', 'multi/4_verified/both_full'):
        assert panel['rates'][key]['count'] == group_count
    assert panel['rates']['key_swap/wrong_neighbor']['count'] == 0
