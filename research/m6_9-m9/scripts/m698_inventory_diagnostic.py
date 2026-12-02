"""Compare the same dev generations under arm-specific and common vocabularies."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from scripts.m694_evaluate import _train_leakage
from scripts.m696_statistics import event_risk
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m698_protocol import fresh, load_freeze
from training.m69_grounding import _words


def inventory(point):
    values = read(checked_ref(point['inventory']))['values']
    return {lang: {_words(value) for value in values[lang]} for lang in ('ru', 'en')}


def score(point, vocabularies):
    observation = read(checked_ref(point['readout']))
    if observation['split'] != 'dev':
        raise ValueError('Cross-inventory diagnosis is available only for the new development panel')
    reference = observation['grounding']['records']
    counts, witnesses = defaultdict(lambda: defaultdict(lambda: [0, 0])), defaultdict(list)
    with checked_ref(reference).open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            for name, words in vocabularies.items():
                hit = _train_leakage(row, words[row['language']], leading=True)
                if name == point['arm'] and hit != row['inventory_hit_legacy_leading']:
                    raise ValueError('The original zero-hit scorer differs from its frozen observation')
                values = counts[name][row['group_id']]
                values[0] += hit
                values[1] += 1
                if hit:
                    witnesses[name].append({'case_id': row['case_id'], 'response': row['text'], 'expected': row['answer']})
    return {'grounding': reference, 'scope': {name: {'risk': event_risk(k), 'generations': witnesses[name]}
                                              for name, k in counts.items()}}


def analyze(args):
    config, _, _, _ = load_freeze(args.freeze)
    seal, decision_pin = ref(args.freeze), ref(args.selection)
    selected = read(checked_ref(decision_pin))
    if selected['status'] != 'PASS' or selected['freeze'] != seal:
        raise ValueError('Expected verified development endpoints')
    results = {}
    for seed in config['training']['seeds']:
        points = {arm: selected['endpoints'][f'{arm}-{seed}'] for arm in ('D0', 'D1')}
        vocab = {arm: inventory(point) for arm, point in points.items()}
        vocab.update(intersection={lang: vocab['D0'][lang] & vocab['D1'][lang] for lang in ('ru','en')},
                     union={lang: vocab['D0'][lang] | vocab['D1'][lang] for lang in ('ru','en')})
        for arm, point in points.items():
            results[f'{arm}-{seed}'] = score(point, vocab)
    write_new(fresh(args.output), {'kind': 'alice.m698.cross-inventory-dev.v1', 'status': 'PASS', 'freeze': seal,
        'selection': decision_pin, 'results': results,
        'interpretation': 'Same existing dev generations and legacy leading-value classifier. Actual arm inventories '
                          'remain the only operational scores. Shared and counter-arm vocabularies are diagnostics.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('freeze', 'selection', 'output'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    analyze(parser.parse_args())
