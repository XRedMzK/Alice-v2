"""Preregistered learning-rate, extension and replication decisions using dev only."""

import argparse
import json
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m694_protocol import fresh_directory, load_freeze

BOTH = 'key_swap/both_full'
CHANGE = 'key_swap/correct_change'
WRONG = 'key_swap/wrong_neighbor'
ABSENT = 'category/absent/absence'


def receipt(path, freeze):
    data = read(path)
    if data['status'] != 'PASS' or data['freeze'] != freeze:
        raise ValueError('Decision input is not a completed run under this freeze')
    return data


def calibrate(args, config, freeze):
    paths = (args.low, args.high)
    data = [receipt(path, freeze) for path in paths]
    cfg = config['training']
    if ([r['peak_lr'] for r in data] != cfg['peak_lrs'] or any(
            (r['phase'], r['steps'], r['arm'], r['seed']) != ('preflight', cfg['preflight_updates'], 'B', cfg['seed']) for r in data)
            or data[0]['generator']['sha256'] != data[1]['generator']['sha256']):
        raise ValueError('LR preflights must differ only in the learning rate')
    trials = []
    for path, run in zip(paths, data, strict=True):
        dev = run['eval'][-1]
        panel = read(checked_ref(dev['result']))
        joint_margins = panel['teacher']['both_positive']['count']
        key = (dev[CHANGE], dev[BOTH], dev[ABSENT], -dev[WRONG], joint_margins, -run['peak_lr'])
        trials.append({'receipt': ref(path), 'dev': dev, 'both_positive_margins': joint_margins,
                       'rank': list(key), 'lr': run['peak_lr']})
    chosen = max(trials, key=lambda row: row['rank'])
    return {'kind': 'alice.m694.lr-selection.v1', 'status': 'PASS', 'freeze': freeze,
            'selected_lr': chosen['lr'], 'trials': trials}


def matched_schedule(a, b, config):
    with checked_ref(a['generator']).open() as left, checked_ref(b['generator']).open() as right:
        count_diff = 0
        for ar, br in zip(left, right, strict=True):
            control, stream = map(json.loads, (ar, br))
            if (control['step'] != stream['step'] or control['match_sha256'] != stream['match_sha256']
                    or control['replay_ids'] != stream['replay_ids'] or control['targets'] != stream['targets']):
                raise ValueError('A/B budget, grounding strata or replay changed within the schedule')
            count_diff += int(control['grounding_token_lengths'] != stream['grounding_token_lengths'])
    a_groups, b_groups = (read(checked_ref(r['train_inventory'])) for r in (a, b))
    if (a_groups['unique_groups'] != config['fixed_pool_groups']
            or b_groups['unique_groups'] != b_groups['group_exposures']
            or b_groups['unique_groups'] < config['min_fresh_groups_per_step'] * b['steps']
            or a_groups['group_exposures'] != b_groups['group_exposures'] or a['targets'] != b['targets']):
        raise ValueError('A/B did not present the scheduled contrast in group diversity')
    return {'different_input_length_packets': count_diff,
            'unique_groups': [a_groups['unique_groups'], b_groups['unique_groups']],
            'group_exposures': b_groups['group_exposures'], 'targets_per_arm': a['targets'],
            'nonpadding_inputs': [a['nonpadding_inputs'], b['nonpadding_inputs']]}


def dev_checks(source, a, b):
    return {'step': b['step'], 'B_correct_change_gain_over_source': b[CHANGE] - source[CHANGE],
            'B_correct_change_gain_over_A': b[CHANGE] - a[CHANGE], 'B_both_full_gain_over_source': b[BOTH] - source[BOTH],
            'B_wrong_neighbor_increase_over_source': b[WRONG] - source[WRONG]}


def ready(row, source_gain):
    return (row['B_correct_change_gain_over_source'] >= source_gain and row['B_correct_change_gain_over_A'] >= 4
            and row['B_both_full_gain_over_source'] >= 4 and row['B_wrong_neighbor_increase_over_source'] <= 4)


def choose(args, config, freeze):
    cfg = config['training']
    paths = {'A': args.a, 'B': args.b}
    source, a, b = [receipt(path, freeze) for path in (args.source, *paths.values())]
    steps = a['steps']
    if ((source['phase'], a['arm'], b['arm']) != ('source', 'A', 'B') or b['steps'] != steps
            or steps not in (cfg['pilot_updates'], cfg['extended_updates']) or a['peak_lr'] != b['peak_lr']
            or a['seed'] != cfg['seed'] or b['seed'] != cfg['seed']):
        raise ValueError('Expected matched main arms and frozen initial M6.9')
    matched = matched_schedule(a, b, cfg)
    latest_a, latest_b = a['eval'][-2:], b['eval'][-2:]
    expected = [n for n in cfg['readouts'] if n <= steps][-2:]
    if [e['step'] for e in latest_a] != expected or [e['step'] for e in latest_b] != expected:
        raise ValueError('The last two scheduled dev readouts are required')
    last = [dev_checks(source['eval'][0], left, right) for left, right in zip(latest_a, latest_b, strict=True)]
    extend = steps == cfg['pilot_updates'] and all(ready(row, source_gain=8) for row in last)
    replicate = not extend and all(ready(row, source_gain=4) for row in last)
    if args.replicate:
        repeat = receipt(args.replicate, freeze)
        if (not replicate or (repeat['arm'], repeat['phase'], repeat['seed'], repeat['steps'], repeat['peak_lr'])
                != ('B', 'replicate', cfg['replicate_seed'], steps, b['peak_lr'])):
            raise ValueError('The replicate does not match this confirmed endpoint budget')
        paths['B_repeat'] = args.replicate
    return {'kind': 'alice.m694.dev-selection.v1', 'status': 'PASS', 'freeze': freeze,
            'endpoints': {arm: ref(path) for arm, path in paths.items()}, 'source': ref(args.source),
            'steps': steps, 'matched_schedule': matched, 'gain_on_dev': last,
            'extend': extend, 'replication_required': replicate}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='operation', required=True)
    for operation, fields in (('lr', ('low', 'high')), ('decide', ('source', 'a', 'b', 'replicate'))):
        command = subs.add_parser(operation)
        for field in ('freeze', 'output', *fields):
            command.add_argument(f'--{field}', type=Path, required=field != 'replicate')
    args = parser.parse_args()
    config, _ = load_freeze(args.freeze)
    target = fresh_directory(args.output)
    result = (calibrate if args.operation == 'lr' else choose)(args, config, ref(args.freeze))
    write_new(target, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
