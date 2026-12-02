import pytest

from scripts.m6910_evaluate import compare, native_output, score_case, summarize
from training.m6910_protocol import CONFIG, read, read_split


def _case(id_, key, value, span, *, role=None, status='value', group='p'):
    return {'case_id': id_, 'group_id': group, 'language': 'ru', 'view': key, 'pair_role': role,
            'record_count': 2, 'format_class': 'well_formed', 'format_family': 'table', 'condition': 'fixture',
            'value': value, 'status': status, 'prompt': 'ток\u00a0пух\u00a0ток', 'visible_values': ['ток', 'пух'],
            'spans': [span] if span is not None else []}


def test_answer_bytes_and_position_are_separate():
    config = read(CONFIG)
    case = _case('p/0', 'base', 'ток', (0, 6), role=0)
    copy = score_case(case, {'status': 'value', 'text': 'ток', 'span': (16, 22)}, config)
    assert copy['exact'] and copy['byte_preserved'] and not copy['correct_span']
    invalid = score_case(case, {'status': 'value', 'text': 'ток', 'span': (0, 7)}, config)
    assert not invalid['exact'] and not invalid['byte_preserved']
    assert native_output(case, 'неизвестно', config) == 'absent'


def test_parse_failure_counts_and_pair_stats_remain_separate():
    config = read(CONFIG)
    first = _case('p/0', 'query0', 'ток', (0, 6), role=0)
    second = _case('p/1', 'query1', 'пух', (8, 14), role=1)
    cases = (first, second)
    correct = [score_case(case, {'status': 'value', 'text': case['value'], 'parsed': True}, config) for case in cases]
    bad = [score_case(case, {'status': 'unsupported', 'text': 'Неподдерживаемый формат.', 'parsed': False}, config)
           for case in cases]
    stats = summarize(bad, config)
    assert stats['metrics']['exact']['total'] == 2 and stats['metrics']['exact']['count'] == 0
    assert stats['metrics']['false_refusal']['count'] == 2 and stats['metrics']['exact_when_parsed']['total'] == 0
    paired = compare(bad, correct, {**config['evaluation'], 'bootstrap_replicates': 64})
    assert paired['exact_delta'] == 1 and paired['paired_binary']['both_full/2']['counts']['trial_only'] == 1


def test_final_reader_requires_prior_dev_lock():
    for split in ('final', 'stress'):
        with pytest.raises(ValueError, match='sealed dev selection'):
            read_split({}, split)
