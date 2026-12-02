"""Carry the positive pilot's second-seed check through to the final endpoint lock."""

import argparse
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m694_protocol import fresh_directory, load_freeze


def seal(args):
    config, _ = load_freeze(args.freeze)
    freeze = ref(args.freeze)
    pilot, final = (read(path) for path in (args.pilot, args.final))
    train = config['training']
    if any(item['freeze'] != freeze or item['status'] != 'PASS' for item in (pilot, final)):
        raise ValueError('Both decisions must use the same frozen protocol')
    if not pilot['extend'] or final['extend'] or (pilot['steps'], final['steps']) != (
            train['pilot_updates'], train['extended_updates']):
        raise ValueError('The positive pilot must have completed the admitted extension')
    for arm, pin in final['endpoints'].items():
        endpoint = read(checked_ref(pin))
        if endpoint['prior'] != pilot['endpoints'][arm]:
            raise ValueError('The final arm does not continue its positive pilot checkpoint')
        start = read(checked_ref(endpoint['prior']))
        with checked_ref(start['generator']).open('rb') as before, checked_ref(endpoint['generator']).open('rb') as after:
            if any(row != after.readline() for row in before):
                raise ValueError('Continued training changed its pilot schedule prefix')
    selection = {**final, 'kind': 'alice.m694.positive-pilot-replication.v1',
                 'replication_required': True, 'replication_trigger': 'Positive primary B pilot at both frozen late dev readouts',
                 'pilot_decision': ref(args.pilot), 'final_dev_decision': ref(args.final),
                 'final_dev_replication_rule_passed': final['replication_required']}
    if args.repeat:
        repeat = read(args.repeat)
        primary = read(checked_ref(final['endpoints']['B']))
        if repeat['status'] != 'PASS' or repeat['freeze'] != freeze or (
                repeat['arm'], repeat['phase'], repeat['seed'], repeat['steps'], repeat['peak_lr']) != (
                'B', 'replicate', train['replicate_seed'], final['steps'], primary['peak_lr']):
            raise ValueError('The repeat differs from the locked B budget or independent seed')
        selection['endpoints'] = {**selection['endpoints'], 'B_repeat': ref(args.repeat)}
    write_new(fresh_directory(args.output), selection)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'pilot', 'final', 'repeat', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=field != 'repeat')
    seal(parser.parse_args())
