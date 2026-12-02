"""Score raw-text systems without passing evaluation metadata to inference."""

from collections import defaultdict
from math import fsum

import numpy as np

from scripts.m696_statistics import paired_binary


STATUS = ('value', 'absent', 'ambiguous', 'unsupported')


def native_output(case, text, config):
    for name, alternatives in config['outputs'][case['language']].items():
        if text in alternatives:
            return name
    return 'value'


def score_case(case, output, config):
    expected = case['status']
    status, text = output['status'], output['text']
    copied = output.get('span')
    original = case['prompt'].encode('utf-8')
    valid_bytes = None
    if copied is not None:
        start, end = copied
        valid_bytes = 0 <= start < end <= len(original) and original[start:end] == text.encode('utf-8')
    expected_spans = {tuple(range_) for range_ in case['spans']}
    exact = status == expected
    if expected == 'value':
        exact = exact and text == case['value'] and (copied is None or valid_bytes)
    elif text:
        exact = exact and text in config['outputs'][case['language']][expected]
    neighbor = set(case['visible_values']) - {case['value']}
    present = expected == 'value'
    return {
        **output, 'case_id': case['case_id'], 'group_id': case['group_id'], 'language': case['language'],
        'view': case['view'], 'pair_role': case['pair_role'], 'record_count': case['record_count'],
        'format_class': case['format_class'], 'format_family': case['format_family'], 'condition': case['condition'],
        'value_bpe': case.get('value_bpe'), 'value_kind': case.get('value_kind'),
        'head_train_value_seen': case.get('head_train_value_seen'), 'expected_status': expected,
        'expected_value': case['value'], 'expected_spans': sorted(expected_spans), 'exact': exact,
        'false_refusal': present and status != 'value', 'false_absent': present and status == 'absent',
        'wrong_neighbor': present and status == 'value' and text in neighbor,
        'out_of_context_value': status == 'value' and text not in case['visible_values'],
        'byte_preserved': valid_bytes, 'correct_span': tuple(copied) in expected_spans if copied else None,
    }


def _percentile(values):
    return np.quantile(values, (.025, .975)).tolist()


def pair_outcomes(rows):
    by_group = defaultdict(list)
    for row in rows:
        if row['pair_role'] is not None:
            by_group[row['group_id']].append(row)
    metrics = defaultdict(dict)
    for group, cases in by_group.items():
        if len(cases) != 2 or any(row['expected_status'] != 'value' for row in cases):
            raise ValueError(f'Sealed pair has missing or invalid roles in {group}')
        size = cases[0]['record_count']
        if cases[1]['record_count'] != size:
            raise ValueError('Both-full requires matched context sizes')
        full = all(row['exact'] for row in cases)
        metrics[f'both_full/{size}'][group] = full
        if len({row['expected_value'] for row in cases}) == 2:
            metrics['correct_change'][group] = full and cases[0]['text'] != cases[1]['text']
    return metrics


def _rate(bits):
    flags = list(bits)
    return {'count': sum(flags), 'total': len(flags), 'value': sum(flags)/len(flags) if flags else None}


def _slice(rows):
    value = [row for row in rows if row['expected_status'] == 'value']
    visible = [row for row in rows if row['status'] == 'value']
    attempted = [row for row in value if row.get('candidate_present') is not None]
    ranked = [row for row in attempted if row['candidate_present']]
    scores = {
        'exact': _rate(row['exact'] for row in rows),
        'correct_refusal': _rate(row['exact'] for row in rows if row['expected_status'] == 'absent'),
        'correct_ambiguity': _rate(row['exact'] for row in rows if row['expected_status'] == 'ambiguous'),
        'correct_unsupported': _rate(row['exact'] for row in rows if row['expected_status'] == 'unsupported'),
        'false_refusal': _rate(row['false_refusal'] for row in value),
        'false_absent': _rate(row['false_absent'] for row in value),
        'wrong_neighbor': _rate(row['wrong_neighbor'] for row in value),
        'out_of_context_value': _rate(row['out_of_context_value'] for row in rows),
        'candidate_recall': _rate(row['candidate_present'] for row in attempted),
        'ranking_conditional': _rate(row.get('rank_correct', False) for row in ranked),
        'ranking_and_decision_conditional': _rate(row['correct_span'] is True for row in ranked),
        'audit_alignment_failure': _rate(row.get('alignment_error', False) for row in rows),
        'byte_preservation': _rate(row['byte_preserved'] for row in visible if row['byte_preserved'] is not None),
        'copy_coverage': _rate(row['status'] == 'value' for row in rows),
        'copy_selective_risk': _rate(not row['exact'] for row in visible),
        'parse_failure': _rate(not row['parsed'] for row in rows if row.get('parsed') is not None),
        'exact_when_parsed': _rate(row['exact'] for row in rows if row.get('parsed')),
    }
    return scores


def _calibration(rows):
    probabilities = [(float(row['absent_probability']), row['expected_status'] == 'absent')
                     for row in rows if row.get('absent_probability') is not None]
    if not probabilities:
        return None
    n = len(probabilities)
    bins = [(lo/10, [(p, x) for p, x in probabilities if min(int(10*p), 9) == lo]) for lo in range(10)]
    bins = [{'lower': lo, 'n': len(items), 'average_probability': fsum(p for p, _ in items)/len(items),
             'observed_rate': sum(x for _, x in items)/len(items)} for lo, items in bins if items]
    ece = fsum(row['n']/n * abs(row['average_probability'] - row['observed_rate']) for row in bins)
    return {'n': n, 'definition': 'Raw softmax probability for absent, with ambiguous and unsupported distinct.',
            'brier': fsum((p-x)**2 for p, x in probabilities)/n, 'ece10': ece, 'bins': bins}


def summarize(rows, config, *, full=True):
    score = _slice(rows)
    for name, groups in pair_outcomes(rows).items():
        score[name] = _rate(groups.values())
    gates = {}
    for name, rule in config['gates'].items():
        value = score.get(name, {}).get('value')
        ok = value is not None and (value >= rule['limit'] if rule['op'] == '>=' else value <= rule['limit'])
        gates[name] = {**rule, 'value': value, 'status': 'PASS' if ok else ('NOT_APPLICABLE' if value is None else 'FAIL')}
    bands = {(name, value): [row for row in rows if row.get(name) == value] for name in ('language', 'format_class')
             for value in sorted({row[name] for row in rows})}
    strat = {f'{name}/{value}': _slice(items) for (name, value), items in bands.items()}
    comparable = [group['exact']['value'] for name, group in strat.items() if name != 'format_class/malformed']
    found = {'metrics': score, 'system_gates': gates,
             'gate': 'PASS' if all(gate['status'] == 'PASS' for gate in gates.values()) else 'FAIL',
             'gate_count': sum(gate['status'] == 'PASS' for gate in gates.values()),
             'strata': strat, 'worst_required_stratum_exact': min(comparable, default=0.)}
    if not full:
        return found
    for axis in ('format_family', 'condition', 'record_count', 'value_bpe', 'value_kind', 'head_train_value_seen'):
        for value in sorted({x.get(axis) for x in rows if x.get(axis) is not None}):
            found['strata'][f'{axis}/{value}'] = _slice([row for row in rows if row.get(axis) == value])
    found['absence_calibration'] = _calibration(rows)
    found['coverage_risk_curve'] = []
    if any(row.get('confidence') is not None for row in rows):
        for threshold in (0., .25, .5, .75, .9):
            visible = [row for row in rows if row['status'] == 'value' and row.get('confidence', 0.) >= threshold]
            found['coverage_risk_curve'].append({'threshold': threshold, 'coverage': len(visible)/len(rows),
                                                 'risk': _rate(not row['exact'] for row in visible)})
    return found


def compare(before, after, settings):
    reference, trial = ({row['case_id']: row for row in observations} for observations in (before, after))
    if reference.keys() != trial.keys() or not reference:
        raise ValueError('Paired comparison requires identical case identities')
    groups = defaultdict(list)
    strata = {}
    for id_, row in reference.items():
        key = row['group_id']
        if key != trial[id_]['group_id']:
            raise ValueError('Matched rows use different context groups')
        groups[key].append(int(trial[id_]['exact']) - int(row['exact']))
        strata.setdefault(key, (row['language'], row['format_class']))
    cells = defaultdict(list)
    for key, changes in groups.items():
        cells[strata[key]].append((sum(changes), len(changes)))
    generator = np.random.default_rng(settings['bootstrap_seed'])
    draws = np.zeros((settings['bootstrap_replicates'], 2), dtype=np.int64)
    for members in cells.values():
        table = np.asarray(members)
        indices = generator.integers(len(members), size=(len(draws), len(members)))
        draws += table[indices].sum(axis=1)
    base, shifted = pair_outcomes(before), pair_outcomes(after)
    return {'exact_delta': sum(map(sum, groups.values()))/len(reference), 'exact_group_ci95': _percentile(draws[:, 0]/draws[:, 1]),
            'contexts': len(groups), 'cases': len(reference),
            'paired_binary': {name: paired_binary(base[name], shifted[name]) for name in base},
            'method': 'Matched whole context bootstrap stratified by language and format. Both-full and correct-change '
                      'use separate exact paired group tests. Stress is reported separately.'}
