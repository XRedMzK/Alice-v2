"""Collect completed M6.9.3 gates, controls and gradient diagnostics."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m693_protocol import CONFIG, EXPERIMENTS, load_freeze
from training.m69_grounding import _words, suite_sha256


def gradient_readout(result):
    rows = result['rows']
    if result['status'] != 'PASS' or len(rows) != 16:
        raise ValueError('Expected the complete fixed-group gradient probe')
    axes = rows[0]['alignment']
    cosines = {axis: {key: mean(row['alignment'][axis][key]['cosine'] for row in rows
                                if row['alignment'][axis][key]['cosine'] is not None)
                      for key in axes[axis]} for axis in axes}
    directions = {}
    for objective in rows[0]['directions']:
        directions[objective] = {}
        for margin in ('m1', 'm2'):
            values = [row['directions'][objective][margin] for row in rows]
            directions[objective][margin] = {
                'decreasing': sum(v['margin_derivative_along_descent'] < 0 for v in values),
                'increasing': sum(v['margin_derivative_along_descent'] > 0 for v in values),
                'mean_opposed_mass_fraction': mean(v['opposed_absolute_mass_fraction'] for v in values
                                                   if v['opposed_absolute_mass_fraction'] is not None),
            }
    return {'groups': len(rows), 'mean_cosines': cosines, 'margin_directions': directions,
            'parameter_delta_norm_by_category': result.get('parameter_delta_norm_by_category'),
            'teacher_positive_slots': [sum(row[margin] > 0 for row in rows) for margin in ('m1', 'm2')],
            'wall_s': result['wall_s']}


def stale_responses(pin):
    exact = Counter()
    total = Counter()
    with checked_ref(pin).open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            if row['view'] != 'value_swap':
                raise ValueError('Expected a seen-key value exchange')
            former_value, = (value for key, value in row['facts'] if key != row['query_key'])
            language = row['language']
            total[language] += 1
            exact[language] += row['text'].strip().casefold() == former_value.casefold()
    return {'count': sum(exact.values()), 'total': sum(total.values()),
            'by_language': {lang: {'count': exact[lang], 'total': total[lang]} for lang in sorted(total)}}


def known_values_on_holdout(pin, train_values):
    counts = Counter()
    with checked_ref(pin).open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            if row['view'] != 'base':
                continue
            counts['total'] += 1
            counts['exact_train_value'] += _words(row['text']) in train_values
            counts['incorrect_non_neighbor'] += not (row['score']['full_answer_correct'] or row['score']['wrong_key_value'])
    return dict(counts)


def run(output, artifacts):
    from alice.native.tokenizer import NativeTokenizer
    from training.m693_data import build_cases

    if output.resolve() != output or output.parent != EXPERIMENTS or output.exists():
        raise ValueError('Choose a new file in experiments/m6_9_3')
    references = {name: ref(path) for name, path in artifacts.items()}
    inputs = {name: read(checked_ref(pin)) for name, pin in references.items()}
    overfit, replay, independent = (inputs[key] for key in ('overfit', 'replay', 'holdout'))
    if (overfit['status'], replay['status'], independent['status']) != ('PASS', 'PASS', 'PASS'):
        raise ValueError('A completed gate and completed evaluations are required')
    if (replay['parent_gate'] != references['overfit'] or independent['gate'] != references['overfit']
            or inputs['transfer']['comparison'] != references['holdout']):
        raise ValueError('Comparison inputs refer to different experiments')
    config, freeze = load_freeze(checked_ref(independent['freeze']))
    cases = build_cases('train', 2, NativeTokenizer(checked_ref(config['tokenizer'])))
    if suite_sha256(cases) != freeze['suites']['train_2']['sha256']:
        raise ValueError('Train values do not match the frozen fixture')
    train_values = {_words(case.value) for case in cases}
    endpoint_subjects = {'source': overfit['source'], 'no_replay': overfit['endpoint'], 'with_replay': replay['endpoint']}
    if any(independent['subjects'][name]['checkpoint'] != pin for name, pin in endpoint_subjects.items()):
        raise ValueError('Holdout checkpoint subjects disagree with training')
    summaries = {}
    for arm in ('transition', 'no_replay', 'with_replay'):
        checkpoint = overfit['transition'] if arm == 'transition' else endpoint_subjects[arm]
        result = inputs[f'gradient_{arm}']
        if result['source'] != checkpoint or result['freeze'] != independent['freeze']:
            raise ValueError('Gradient checkpoint subjects disagree with training')
        summaries[arm] = gradient_readout(result)
    generalized = independent['generalization_gate'] == 'PASS'
    primary = independent['decisions']['no_replay']['gates']
    transfer_failure = any(primary[key]['status'] == 'FAIL' for key in
                           ('key_swap_both_full_min', 'key_swap_correct_change_min', 'key_swap_wrong_neighbor_max'))
    replay_interference = replay['train_gate'] != 'PASS'
    findings = {'minimal_task_does_not_learn': False, 'replay_breaks_training_pairs': replay_interference,
                'training_pairs_learned_without_transfer': transfer_failure, 'eligible_for_further_evaluation': generalized}
    write_new(output, {'kind': 'alice.m693.binding-decision.v1', 'config': ref(CONFIG), 'artifacts': references,
                       'overfit_gate': overfit['status'], 'replay_train_gate': replay['train_gate'],
                       'generalization_gate': independent['generalization_gate'], 'outcomes': findings,
                       'historical_m652_gate': 'FAIL', 'activation_intervention': 'CONDITION_NOT_MET',
                       'holdout_gates': {name: v['gates'] for name, v in independent['decisions'].items()},
                       'stale_responses': {name: stale_responses(v['panels']['seen_key_rebinding']['records'])
                                           for name, v in independent['subjects'].items()},
                       'holdout_train_values': {name: known_values_on_holdout(v['panels']['L3']['records'], train_values)
                                                for name, v in independent['subjects'].items()},
                       'gradients': summaries})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    fields = ('overfit', 'replay', 'holdout', 'transfer', 'gradient_transition', 'gradient_no_replay', 'gradient_with_replay')
    for name in ('output', *fields):
        parser.add_argument(f'--{name.replace("_", "-")}', type=Path, required=True)
    args = parser.parse_args()
    run(args.output.absolute(), {name: getattr(args, name) for name in fields})
