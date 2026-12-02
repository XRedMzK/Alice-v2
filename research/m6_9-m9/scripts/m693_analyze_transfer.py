"""Summarize independent predictions by tokenizer width and teacher margin sign."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_metrics import _Bootstrap, _leading_binding, _summarize
from training.m691_protocol import checked_ref, read
from training.m693_data import build_cases
from training.m693_protocol import EXPERIMENTS, load_freeze


def widths(tokenizer, language, key, value):
    return language, len(tokenizer.encode_user_text(key)), len(tokenizer.encode_user_text(value))


def summarize(rows, config):
    if not rows:
        return None
    boot = _Bootstrap({g: pair[0]['language'] for g, pair in rows.items()},
                      config['bootstrap_replicates'], config['bootstrap_seed'])
    metrics = {key: {} for key in ('both_full', 'correct_change', 'wrong_neighbor', 'both_teacher_positive')}
    slot_positive = [0, 0]
    for group, pair in rows.items():
        a, b = sorted(pair, key=lambda row: row['key_slot'])
        signs = [row['teacher']['correct']['mean_logp'] > row['teacher']['wrong']['mean_logp'] for row in (a, b)]
        for i, positive in enumerate(signs):
            slot_positive[i] += positive
        for metric, count, total in (
            ('both_full', all(row['score']['full_answer_correct'] for row in (a, b)), 1),
            ('correct_change', all(_leading_binding(row) for row in (a, b)), 1),
            ('wrong_neighbor', sum(row['score']['wrong_key_value'] for row in (a, b)), 2),
            ('both_teacher_positive', all(signs), 1),
        ):
            metrics[metric][group] = (int(count), total)
    return {'groups': len(rows), 'slot_positive_margins': slot_positive,
            **{key: _summarize(counts, boot) for key, counts in metrics.items()}}


def run(freeze, comparison, output):
    from alice.native.tokenizer import NativeTokenizer

    config, _ = load_freeze(freeze)
    result = read(comparison)
    if result['status'] != 'PASS' or result['freeze'] != ref(freeze):
        raise ValueError('A completed comparison of the frozen holdout is required')
    output = output.absolute()
    if output.resolve() != output or output.parent != EXPERIMENTS or output.exists():
        raise ValueError('Choose a new file in experiments/m6_9_3')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    trained_widths = {widths(tokenizer, c.language, c.query_key, c.value) for c in build_cases('train', 2, tokenizer)}
    histograms = {}
    subjects = {}
    for name, subject in result['subjects'].items():
        path = checked_ref(subject['panels']['L3']['records'])
        groups = defaultdict(list)
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['view'] == 'base':
                    groups[row['group_id']].append(row)
        if len(groups) != config['evaluation']['holdout_groups'] or any(len(pair) != 2 for pair in groups.values()):
            raise ValueError('Expected two base predictions per independent group')
        by_width = defaultdict(dict)
        for group, pair in groups.items():
            width_a, width_b = (widths(tokenizer, r['language'], r['query_key'], dict(r['facts'])[r['query_key']]) for r in pair)
            if width_a != width_b:
                raise ValueError('Independent base pair is not width matched')
            by_width[width_a][group] = pair
        for width, members in by_width.items():
            histograms.setdefault(width, Counter())[name] = len(members)
        subjects[name] = {'all': summarize(groups, config['evaluation']),
                          'by_width': {'|'.join(map(str, width)): summarize(members, config['evaluation'])
                                       for width, members in sorted(by_width.items())},
                          'train_width': summarize({group: pair for width in by_width if width in trained_widths
                                                    for group, pair in by_width[width].items()}, config['evaluation']),
                          'unseen_width': summarize({group: pair for width in by_width if width not in trained_widths
                                                     for group, pair in by_width[width].items()}, config['evaluation'])}
    if any(len(counts) != len(subjects) or len(set(counts.values())) != 1 for counts in histograms.values()):
        raise ValueError('Holdout width distribution differs across subjects')
    write_new(output, {'kind': 'alice.m693.exploratory-transfer.v1', 'comparison': ref(comparison),
                       'train_widths': sorted(trained_widths), 'subjects': subjects})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'comparison', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    args = parser.parse_args()
    run(args.freeze, args.comparison, args.output)
