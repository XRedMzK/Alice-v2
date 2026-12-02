"""Record the measured D2 research decision and provenance without opening held inputs."""

import argparse
from collections import Counter
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m699_protocol import fresh, load_freeze


def finalize(args):
    _, frozen, _, _, _ = load_freeze(args.freeze)
    freeze, selection_pin = ref(args.freeze), ref(args.selection)
    selection = read(checked_ref(selection_pin))
    if selection['status'] != 'PASS' or selection['freeze'] != freeze or selection['execution'] != 'PASS':
        raise ValueError('Expected a complete sealed experiment before making a decision')
    needs_holdout = selection['holdout_status'] == 'ELIGIBLE_PENDING_LOCK'
    if needs_holdout != (args.holdout is not None):
        raise ValueError('Confirmation is accepted only for a positive authorized lock')
    held = {'status': selection['holdout_status']}
    criteria = {'execution': 'PASS', **selection['by_arm']['D2'],
                'research_mechanism': selection['research']['mechanistic_localization'],
                'research_D2_intervention': selection['research']['D2_intervention'],
                'dev_inventory_zero_hit': selection['by_arm']['D2']['memorization'],
                'memorization': 'NOT_EVALUATED', 'noninferiority': 'NOT_EVALUATED', 'promotion': 'FAIL'}
    if needs_holdout:
        pointer = ref(args.holdout)
        confirmation = read(checked_ref(pointer))
        if confirmation['status'] != 'PASS' or confirmation['freeze'] != freeze:
            raise ValueError('Expected a complete held result under the local lock')
        held = {'status': 'PASS', 'result': pointer}
        criteria.update(confirmation['comparison']['statuses'], promotion=confirmation['promotion'])
    resources, totals = {}, Counter()
    checkpoints = {'source': read(checked_ref(selection['source']))['checkpoint']}
    endpoints = selection['endpoints']
    for name, point in endpoints.items():
        run = read(checked_ref(point['receipt']))
        checkpoints[name] = {'endpoint': run['checkpoint'], 'verification': run['verification']}
        base = {key: run[key] for key in ('arm', 'seed', 'updates', 'resources', 'wall_s', 'runtime', 'cache_before', 'cache_after')}
        if run['arm'] == 'D2':
            keys = ('token_counts', 'cuda_seconds', 'optimizer_wall_s', 'training_energy_wh', 'restart_verification')
            base.update({key: run[key] for key in keys})
            totals.update(run['cuda_seconds'])
            checkpoints[name].update(trajectory=run['checkpoints'], restart_states=run['restart_states'])
        else:
            base['historical'] = run['historical']
        resources[name] = base
    trials = [row for row in resources.values() if row['arm'] == 'D2']
    metrics = {'new_updates': sum(row['updates'] for row in trials), 'cuda_seconds': dict(totals),
               'optimizer_wall_s': sum(row['optimizer_wall_s'] for row in trials),
               'training_energy_wh': sum(row['training_energy_wh'] for row in trials),
               'total_run_energy_wh': sum(row['resources']['gpu_energy_wh'] for row in resources.values()),
               'training_tokens': {name: row['token_counts']['1024'] for name, row in resources.items() if row['arm'] == 'D2'}}
    write_new(fresh(args.output), {'kind': 'alice.m699.final.v1', 'status': 'PASS', 'freeze': freeze,
        'selection': selection_pin, 'pretraining_diagnosis': frozen['diagnostic'], 'held': held, 'criteria': criteria,
        'research': selection['research'], 'checkpoints': checkpoints, 'resources': resources, 'totals': metrics,
        'historical_m652_gate': 'FAIL', 'historical_m697_promotion': 'FAIL', 'historical_m698_promotion': 'FAIL'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('freeze', 'selection', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--holdout', type=Path)
    finalize(parser.parse_args())
