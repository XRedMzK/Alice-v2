"""Record measured resources and distinguish dev evidence from held promotion."""

import argparse
from collections import Counter
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m698_protocol import fresh, load_freeze


def summarize(args):
    config, frozen, _, _ = load_freeze(args.freeze)
    seal = ref(args.freeze)
    decision = read(checked_ref(ref(args.selection)))
    if decision['freeze'] != seal or decision['status'] != 'PASS' or decision['execution'] != 'PASS':
        raise ValueError('Expected a completed development decision')
    closed = decision['holdout_status'] == 'CLOSED_DEV_GATE'
    if (closed and args.holdout is not None) or (not closed and args.holdout is None):
        raise ValueError('The held artifact is only accepted for a successfully opened dev lock')
    holdout = read(checked_ref(ref(args.holdout))) if args.holdout is not None else None
    if holdout is not None and (holdout['freeze'] != seal or holdout['status'] != 'PASS'):
        raise ValueError('Held execution differs from this protocol')
    source, checkpoints, resources = read(checked_ref(decision['source'])), {'source': config['source']}, {}
    for name, point in decision['endpoints'].items():
        run = read(checked_ref(point['receipt']))
        checked_ref(point['checkpoint'])
        row = {'readout_receipt': point['receipt'], 'checkpoint': point['checkpoint'], 'new_updates': run['updates'],
               'runtime': run['runtime'], 'cache_before': run['cache_before'], 'cache_after': run['cache_after'],
               'verification': run['verification'], 'evaluation_and_new_training': run['resources'], 'wall_s': run['wall_s']}
        checkpoints[name] = point['checkpoint']
        if run['arm'] == 'D0':
            previous = read(checked_ref(frozen['baseline'][str(run['seed'])]['receipt']))
            row['historical_training'] = {key: previous[key] for key in ('updates', 'token_counts', 'cuda_seconds',
                                          'training_energy_wh', 'optimizer_wall_s', 'wall_s', 'resources')}
        else:
            row['new_training'] = {key: run[key] for key in ('token_counts', 'cuda_seconds', 'training_energy_wh',
                                                             'optimizer_wall_s')}
        resources[name] = row
    timing = Counter()
    measured = [x['new_training'] for x in resources.values() if 'new_training' in x]
    for row in measured:
        timing.update(row['cuda_seconds'])
    arm = decision['by_arm']['D1']
    criteria = {'execution': 'PASS', 'grounding': arm['statuses']['grounding'], 'language': arm['statuses']['language'],
                'generation': arm['statuses']['generation'], 'recurrent_errors': arm['statuses']['recurrent_errors'],
                'checkpoint_reload': arm['statuses']['reload'], 'memorization_dev_inventory': arm['dev_zero_inventory_hits'],
                'memorization_audit': 'NOT_EVALUATED_CLOSED_HOLDOUT', 'noninferiority': 'NOT_EVALUATED_CLOSED_HOLDOUT',
                'promotion': 'FAIL' if closed else holdout['scaling_decision']}
    if holdout is not None:
        final = holdout['comparison']['statuses']
        criteria.update(final, memorization_audit=final['memorization'])
    write_new(fresh(args.output), {'kind': 'alice.m698.final-report.v1', 'status': 'PASS', 'freeze': seal,
        'selection': ref(args.selection), 'selection_type': decision['selection_type'], 'selected': decision['selected'],
        'held': {'status': 'CLOSED_DEV_GATE'} if closed else {'status': 'PASS', 'receipt': ref(args.holdout)},
        'criteria': criteria, 'checkpoints': checkpoints, 'resources': resources, 'source_dev': source['resources'],
        'new_training_summary': {'updates': sum(x['new_updates'] for x in resources.values()), 'cuda_seconds': dict(timing),
            'optimizer_wall_s': sum(x['optimizer_wall_s'] for x in measured),
            'training_energy_wh': sum(x['training_energy_wh'] for x in measured),
            'training_targets_by_seed': {name: value['new_training']['token_counts']['1024']['grounding']
                                         for name, value in resources.items() if 'new_training' in value}},
        'historical_m652_gate': 'FAIL', 'historical_m697_promotion': 'FAIL'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('freeze', 'selection', 'output'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    parser.add_argument('--holdout', type=Path)
    summarize(parser.parse_args())
