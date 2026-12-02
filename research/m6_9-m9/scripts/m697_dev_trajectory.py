"""Export all frozen development readouts without loading the final holdout."""

import argparse
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m697_protocol import fresh, load_freeze


def language_summary(language):
    return {name: {'macro_ce': value['macro_ce'], 'narrative_ce': value['narrative_ce'],
                  'by_domain': value['by_domain']} for name, value in (
                      ('archived', language), ('independent', language['independent']))}


def summarize(selection, frozen):
    records = []
    for name, endpoint in selection['endpoints'].items():
        run = read(checked_ref(endpoint['receipt']))
        for step, pin in run['dev'].items():
            observation = read(checked_ref(pin))
            if observation['split'] != 'dev' or observation['panel'] != frozen['suites']['dev']:
                raise ValueError(f'{name} step {step} does not use the frozen development panel')
            grounding = observation['grounding']
            records.append({'arm': endpoint['arm'], 'seed': endpoint['seed'], 'step': int(step), 'readout': pin,
                'grounding': grounding['rates'], 'inventory_hits': grounding['inventory_hits'],
                'canary_evidence': grounding['canary_evidence'], 'language': language_summary(observation['language']),
                'generation': observation['generation'], 'repetition': observation['repetition'],
                'dialogue': observation['dialogue'], 'source_relative_gates': selection['dev_gates'][name][step]})
    return sorted(records, key=lambda row: (row['seed'], row['arm'], row['step']))


def main(args):
    config, frozen, _ = load_freeze(args.freeze)
    selected = read(checked_ref(ref(args.selection)))
    if selected['status'] != 'PASS' or selected['freeze'] != ref(args.freeze):
        raise ValueError('Expected the verified dev selection for this freeze')
    records = summarize(selected, frozen)
    training = config['training']
    expected = {(arm, seed, step) for arm in training['arms'] for seed in training['seeds']
                for step in training['readouts']}
    observed = {(row['arm'], row['seed'], row['step']) for row in records}
    if len(records) != len(expected) or observed != expected:
        raise ValueError('Missing or duplicate dev checkpoint')
    write_new(fresh(args.output), {'kind': 'alice.m697.dev-trajectory.v1', 'status': 'PASS',
        'freeze': ref(args.freeze), 'selection': ref(args.selection), 'source_dev': selected['source_dev'],
        'rows': records, 'definition': 'Full free generations, paired and sliced grounding statistics at all required '
        'control steps. Every raw generation and detailed language receipt is linked from its readout. Dev headline '
        'record counts are canonical. Critical slices include pre-frozen supplemental four-record pairs.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'selection', 'output'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    main(parser.parse_args())
