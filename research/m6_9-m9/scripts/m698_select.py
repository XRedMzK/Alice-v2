"""Produce the eligibility-first decision from the new development data only."""

import argparse
from pathlib import Path
from statistics import pstdev

from scripts.m696_holdout import _language_comparison
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m698_protocol import design_power, fresh, load_freeze


PRIMARY = 'multi/4_verified/both_full'
ARMS = ('D0', 'D1')
MANDATORY = ('grounding', 'language', 'generation', 'recurrent_errors', 'reload')


def eligibility(gates, verification):
    return {**{name: gates[name]['status'] for name in MANDATORY[:-1]}, 'reload': verification['status']}


def _margin(check):
    if check['value'] is None:
        return -1.0
    return check['value'] - check['limit'] if check['operator'] == '>=' else check['limit'] - check['value']


def _status(values):
    return 'PASS' if all(value == 'PASS' for value in values) else 'FAIL'


def rank_candidate(seed_rows):
    all_gates = [value['gates'] for value in seed_rows]
    margins = [min(_margin(row) for row in gates['grounding']['checks'].values()) for gates in all_gates]
    critical = min(_margin(value) for gates in all_gates for name, value in gates['grounding']['checks'].items()
                   if name.startswith('critical/'))
    language = max(max(0.0, *(check['value'] for check in gates['language']['checks'].values())) for gates in all_gates)
    return [-min(margins), -critical, pstdev(margins), language]


def diagnostic_order(row):
    language_and_reload = row['statuses']['language'] == row['statuses']['reload'] == 'PASS'
    return (not language_and_reload, not row['eligible'], *row['rank'], row['arm'] != 'D0')


def choose_size(config, pairs):
    actual = {seed: (row['counts']['trial_only'] + row['counts']['baseline_only']) / row['groups']
              for seed, row in pairs.items()}
    q = max(actual.values())
    settings = config['evaluation']
    sizes = settings['holdout_group_options']
    power = {str(n): design_power(config, n, q) for n in sizes}
    preferred = next((n for n in sizes if power[str(n)] >= settings['power_target']), sizes[-1])
    return {'actual_dev_discordance_by_seed': actual, 'design_discordance': q, 'size': preferred,
            'power_at_true_equality': power, 'meets_target': power[str(preferred)] >= settings['power_target']}


def _readout(pin, frozen):
    row = read(checked_ref(pin))
    if row['split'] != 'dev' or row['panel'] != frozen['suites']['dev']:
        raise ValueError('A development score does not use the new preregistered cohort')
    return row


def _valid_run(pin, freeze, config):
    result = read(checked_ref(pin))
    if (result['kind'] != 'alice.m698.run-result.v1' or result['status'] != 'PASS' or result['freeze'] != freeze
            or result['source'] != config['source'] or result['cache_before'] != result['cache_after']):
        raise ValueError('A readout receipt failed immutable source or runtime validation')
    return result


def _check_budget(run, config, frozen):
    from training.m694_training import learning_rate
    from training.m698_protocol import load_config
    from training.m698_training import rows

    seed, arm = str(run['seed']), run['arm']
    plan = config['training']
    checkpoint = checked_ref(run['checkpoint'])
    checked_ref(run['inventory'])
    if arm == 'D0':
        baseline = frozen['baseline'][seed]
        if (run['updates'] != 0 or run['checkpoint'] != baseline['checkpoint'] or run['historical'] != baseline['receipt']
                or run['inventory'] != baseline['inventory'] or set(run['dev']) != {'1024'}):
            raise ValueError('D0 must use the verified archived D checkpoint')
        return
    if (run['updates'] != plan['updates'] or not run['teacher_unchanged']
            or run['token_counts']['1024']['grounding'] != plan['grounding_targets']
            or set(run['dev']) != {str(step) for step in plan['readouts']}):
        raise ValueError('D1 did not complete every qualifying step and measure')
    meta = read(checkpoint.with_suffix('.json'))
    if (meta['checkpoint'] != run['checkpoint'] or meta['seed'] != run['seed'] or meta['freeze'] != run['freeze']
            or meta['arm'] != 'D1' or meta['step'] != plan['updates']):
        raise ValueError('D1 checkpoint metadata differs')
    _, _, optimizer = load_config()
    actual, training, planned, natural = (rows(pin) for pin in (run['schedule'], run['metrics'],
                    frozen['d1_schedules'][seed]['records'], frozen['baseline'][seed]['replay']))
    count = 0
    for count, (record, update, ground, replay) in enumerate(zip(actual, training, planned, natural, strict=True), 1):
        if (record != {**ground, 'replay': replay} or record['step'] != count or update['step'] != count
                or update['learning_rate'] != learning_rate(count, optimizer['peak_lr'], optimizer)):
            raise ValueError(f'Frozen D1 packet, natural replay or learning rate differs at {count}')
    if count != plan['updates']:
        raise ValueError('Training logs did not contain 1024 updates')


def _trajectory_record(seed, arm, step, pin, row, gates):
    ce = {name: {'macro_ce': value['macro_ce'], 'narrative_ce': value['narrative_ce'], 'by_domain': value['by_domain']}
          for name, value in (('archived', row['language']), ('independent', row['language']['independent']))}
    return {'seed': seed, 'arm': arm, 'step': int(step), 'readout': pin, 'grounding': row['grounding']['rates'],
            'language': ce, 'inventory_hits': row['inventory_hits'], 'repetition': row['repetition'],
            'generation': row['generation'], 'gates': gates}


def select(args):
    from scripts.m698_evaluate import compare_paired, evaluate_gates

    config, frozen, _, _ = load_freeze(args.freeze)
    freeze, source_pin = ref(args.freeze), ref(args.source)
    source_run = _valid_run(source_pin, freeze, config)
    if source_run['arm'] != 'source' or source_run['updates'] != 0 or source_run['checkpoint'] != config['source']:
        raise ValueError('Expected the unmodified M6.9 source readout')
    source = _readout(source_run['dev']['0'], frozen)
    seeds, receipts, trajectories, endpoints = config['training']['seeds'], {}, [], {}
    for path in args.receipts:
        pin = ref(path)
        run = _valid_run(pin, freeze, config)
        name = f'{run["arm"]}-{run["seed"]}'
        if run['arm'] not in ARMS or run['seed'] not in seeds or name in receipts:
            raise ValueError('Unexpected or duplicate development trajectory')
        _check_budget(run, config, frozen)
        receipts[name] = (run, pin)
    if set(receipts) != {f'{arm}-{seed}' for seed in seeds for arm in ARMS}:
        raise ValueError('The paired common-budget rectangle is incomplete')
    paired, trials, by_seed = {}, {}, {}
    for seed in seeds:
        for arm in ARMS:
            name = f'{arm}-{seed}'
            run, pointer = receipts[name]
            for step, pin in run['dev'].items():
                row = _readout(pin, frozen)
                gates = evaluate_gates(config, source, row)
                trajectories.append(_trajectory_record(seed, arm, step, pin, row, gates))
                if step == '1024':
                    trials[name] = row
                    by_seed.setdefault(str(seed), {})[arm] = {'gates': gates, 'statuses': eligibility(gates, run['verification']),
                        'inventory_hits': row['inventory_hits'], 'paired_language_vs_source': _language_comparison(config, source, row)}
            endpoints[name] = {'arm': arm, 'seed': seed, 'checkpoint': run['checkpoint'], 'inventory': run['inventory'],
                               'verification': run['verification'], 'readout': run['dev']['1024'], 'receipt': pointer}
        left, right = (trials[f'{arm}-{seed}'] for arm in ARMS)
        paired[str(seed)] = {'grounding': compare_paired(config, left, right), 'language': _language_comparison(config, left, right)}
    by_arm = {}
    for arm in ARMS:
        seed_rows = [by_seed[str(seed)][arm] for seed in seeds]
        statuses = {name: _status([row['statuses'][name] for row in seed_rows]) for name in MANDATORY}
        by_arm[arm] = {'arm': arm, 'statuses': statuses, 'eligible': all(state == 'PASS' for state in statuses.values()),
                       'rank': rank_candidate(seed_rows),
                       'dev_zero_inventory_hits': _status(['PASS' if not row['inventory_hits']['observed_events']
                                                          else 'FAIL' for row in seed_rows])}
    eligible = by_arm['D1']['eligible']
    final = 'D1' if eligible else min(by_arm, key=lambda arm: diagnostic_order(by_arm[arm]))
    planning = choose_size(config, {seed: row['grounding'][PRIMARY] for seed, row in paired.items()})
    expected_count = len(seeds) * (len(config['training']['readouts']) + 1)
    if len(trajectories) != expected_count:
        raise ValueError('Missing fresh development readout')
    write_new(fresh(args.trajectory), {'kind': 'alice.m698.development-trajectory.v1', 'status': 'PASS', 'freeze': freeze,
        'records': trajectories, 'd0_archived_separate_panel': {seed: row['historical_dev'] for seed, row in frozen['baseline'].items()},
        'scope': 'D1 has all seven fresh control points. D0 has fresh step-1024 evaluation only. Earlier historical '
                 'D0 readouts use a different panel and are linked as archived evidence.'})
    write_new(fresh(args.output), {'kind': 'alice.m698.selection.v1', 'status': 'PASS', 'freeze': freeze, 'execution': 'PASS',
        'source': source_pin, 'endpoints': endpoints, 'seeds': seeds, 'common_step': 1024, 'by_arm': by_arm, 'by_seed': by_seed,
        'paired_dev_D1_minus_D0': paired, 'trajectory': ref(args.trajectory), 'selected': final,
        'selection_type': 'promotable_candidate_pending_holdout' if eligible else 'diagnostic_candidate',
        'holdout_status': 'ELIGIBLE_PENDING_LOCK' if eligible else 'CLOSED_DEV_GATE',
        'holdout_design': {**planning, 'locked_group_count': planning['size'] if eligible else None},
        'promotion': 'PENDING_HOLDOUT' if eligible else 'FAIL_DEV_GATE',
        'historical_m652_gate': 'FAIL', 'historical_m697_promotion': 'FAIL'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'source', 'trajectory', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--receipts', nargs='+', type=Path, required=True)
    select(parser.parse_args())
