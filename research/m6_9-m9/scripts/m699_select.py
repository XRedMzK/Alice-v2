"""Compare the full D0/D1/D2 dev rectangle before any held data can be opened."""

import argparse
from pathlib import Path
from statistics import mean

from scripts.m696_holdout import _language_comparison
from scripts.m699_evaluate import compare_paired as compare, evaluate_gates
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m698_training import rows
from training.m699_protocol import fresh, load_freeze, power_design
from training.m699_training import RUN_KIND


ARMS = ('D0', 'D1', 'D2')
PRIMARY = 'multi/4_verified/both_full'
REQUIRED = ('grounding', 'language', 'generation', 'recurrent_errors', 'reload')
RU1 = 'lexical/ru/1/novel_simple/4_verified/both_full'
RU4 = 'lexical/ru/4/novel_simple/4_verified/both_full'
EN = 'critical/novel_simple/en/4_verified/both_full'
HARD = 'critical/hard_key/4_verified/both_full'
ABSENT = 'category/absent/absence'
NEIGHBOR = 'binding/all/wrong_neighbor'
OOC = 'binding/all/out_of_context_value'


def _status(ok):
    return 'PASS' if ok else 'FAIL'


def gates(config, source, trial, verification):
    found = evaluate_gates(config, source, trial)
    found['reload'] = {'status': verification['status']}
    return found


def _point(row, name):
    return row['grounding']['rates'][name]['accuracy']


def research(config, results, paired, mechanism):
    settings = config['research']
    endpoints = config['training']['seeds']

    def deltas(metric, base='D1'):
        return {str(seed): _point(results[f'D2-{seed}'], metric) - _point(results[f'{base}-{seed}'], metric)
                for seed in endpoints}

    def bounded(metric, threshold, base='D1', sign=1):
        diff = deltas(metric, base)
        return {'status': _status(all(sign * value >= threshold for value in diff.values())),
                'delta_by_seed': diff, 'oriented_floor': threshold}

    def improvement(metric, threshold, sign=1):
        diff = deltas(metric)
        oriented = [sign * value for value in diff.values()]
        return {'status': _status(min(oriented) >= 0 and mean(oriented) >= threshold),
                'delta_by_seed': diff, 'oriented_mean_floor': threshold}

    ru1 = {str(seed): paired[str(seed)]['D2_minus_D1']['grounding'][RU1] for seed in endpoints}
    ru1_ok = [seed for seed, row in ru1.items() if row['proportion_difference'] >= settings['ru1_increase_min']
              and row['lexical_context_ci95'] is not None and row['lexical_context_ci95'][0] >= 0]
    en = bounded(EN, -settings['en_novel_drop_vs_d0_max'], 'D0')
    en_gain = deltas(EN)
    en.update(delta_vs_d1_by_seed=en_gain, status=_status(en['status'] == 'PASS' and mean(en_gain.values()) > 0))
    checks = {
        'ru4_retention': bounded(RU4, -settings['ru4_drop_max']),
        'ru1_effect_or_localization': {'status': _status(len(ru1_ok) >= settings['ru1_positive_seed_min'] or mechanism == 'PASS'),
                                      'qualifying_training_seeds': ru1_ok, 'mechanism': mechanism},
        'en_novel_recovery': en,
        'hard_key': improvement(HARD, settings['hard_key_improvement_min']),
        'refusal': improvement(ABSENT, settings['absence_improvement_min']),
        'wrong_neighbor_all': improvement(NEIGHBOR, settings['wrong_neighbor_all_reduction_min'], sign=-1),
        'out_of_context': bounded(OOC, -settings['out_of_context_increase_max'], sign=-1),
    }
    return {'mechanistic_localization': mechanism,
            'D2_intervention': _status(all(row['status'] == 'PASS' for row in checks.values())),
            'checks': checks}


def readout(pointer, frozen):
    observation = read(checked_ref(pointer))
    if observation['split'] != 'dev' or observation['panel'] != frozen['suites']['dev']:
        raise ValueError('Dev metrics must use the sealed independent panel')
    return observation


def valid_run(pin, config, frozen, freeze, recipe):
    from training.m694_training import learning_rate

    run = read(checked_ref(pin))
    if (run['kind'] != RUN_KIND or run['status'] != 'PASS' or run['freeze'] != freeze
            or run['source'] != config['source'] or run['cache_before'] != run['cache_after']
            or run['cache_before']['sha256'] != config['runtime']['cache_manifest_sha256']):
        raise ValueError('Run receipt did not preserve the frozen source or numerical runtime')
    arm, seed = run['arm'], run['seed']
    if arm == 'source':
        if run['updates'] or run['checkpoint'] != config['source'] or set(run['dev']) != {'0'}:
            raise ValueError('Expected the actual M6.9 source')
        return run
    if (arm not in ARMS or seed not in config['training']['seeds'] or run['verification']['status'] != 'PASS'):
        raise ValueError('Unexpected or unverified paired run')
    checked_ref(run['checkpoint'])
    checked_ref(run['inventory'])
    if arm != 'D2':
        original = frozen['controls'][f'{arm}-{seed}']
        if (run['updates'] or run['checkpoint'] != original['checkpoint'] or run['historical'] != original['receipt']
                or run['inventory'] != original['inventory'] or set(run['dev']) != {'1024'}):
            raise ValueError('An archived control was changed or trained again')
        return run
    plan = config['training']
    expected = set(map(str, plan['readouts']))
    if (run['updates'] != plan['updates'] or not run['teacher_unchanged'] or run['restart_verification']['status'] != 'PASS'
            or run['token_counts']['1024']['grounding'] != plan['grounding_targets']
            or any(set(run[key]) != expected for key in ('dev', 'checkpoints', 'restart_states'))):
        raise ValueError('D2 did not preserve the fixed budget and all seven restart states')
    for step, pointer in run['checkpoints'].items():
        path = checked_ref(pointer)
        checked_ref(run['restart_states'][step])
        meta = read(path.with_suffix('.json'))
        if (meta['checkpoint'], meta['freeze'], meta['seed'], meta['step']) != (pointer, freeze, seed, int(step)):
            raise ValueError('D2 checkpoint metadata differs from the recorded update')
    expected_packets = frozen['d2_schedules'][str(seed)]['records']
    previous = read(checked_ref(frozen['previous']))
    expected_replay = previous['baseline'][str(seed)]['replay']
    pos = 0
    for pos, (actual, planned, replay, metrics) in enumerate(zip(*map(rows, (
            run['schedule'], expected_packets, expected_replay, run['metrics'])), strict=True), 1):
        if (actual != {**planned, 'replay': replay} or metrics['step'] != pos
                or metrics['learning_rate'] != learning_rate(pos, recipe['peak_lr'], recipe)):
            raise ValueError(f'Saved D2 packet, KL or learning rate differs at {pos}')
    if pos != plan['updates']:
        raise ValueError('Incomplete D2 optimizer trace')
    return run


def _trajectory(arm, seed, step, pin, observation, gates_found):
    return {'arm': arm, 'seed': seed, 'step': int(step), 'readout': pin, 'gates': gates_found,
            'grounding': observation['grounding']['rates'], 'language': {name: {key: body[key] for key in (
                'macro_ce', 'narrative_ce', 'by_domain')}
                for name, body in (('archived', observation['language']), ('independent', observation['language']['independent']))},
            'inventory_hits': observation['inventory_hits'], 'common_inventory_hits': observation['common_inventory_hits'],
            'recurrent_errors': observation['recurrent_errors'],
            'generation': observation['generation'], 'repetition': observation['repetition'],
            'binding_probes': observation['binding_probes']}


def select(args):
    config, frozen, _, recipe, _ = load_freeze(args.freeze)
    freeze = ref(args.freeze)
    source_run = valid_run(ref(args.source), config, frozen, freeze, recipe)
    source = readout(source_run['dev']['0'], frozen)
    expected = {f'{arm}-{seed}' for seed in config['training']['seeds'] for arm in ARMS}
    endpoints, results, records, scores = {}, {}, [], {}
    for file in args.receipts:
        pointer = ref(file)
        run = valid_run(pointer, config, frozen, freeze, recipe)
        name = f'{run["arm"]}-{run["seed"]}'
        if name not in expected or name in endpoints or run['runtime'] != source_run['runtime']:
            raise ValueError(f'Invalid or duplicate paired run {name}')
        for step, pin in sorted(run['dev'].items(), key=lambda item: int(item[0])):
            observation = readout(pin, frozen)
            found = gates(config, source, observation, run['verification'])
            records.append(_trajectory(run['arm'], run['seed'], step, pin, observation, found))
            if step == '1024':
                results[name], scores[name] = observation, found
        endpoints[name] = {key: run[key] for key in ('checkpoint', 'inventory', 'verification', 'arm', 'seed')}
        endpoints[name].update(receipt=pointer, readout=run['dev']['1024'])
    if set(endpoints) != expected:
        raise ValueError('The new dev matrix is incomplete')
    paired, design_q = {}, {}
    for seed in config['training']['seeds']:
        paired[str(seed)] = {}
        for control in ('D1', 'D0'):
            a, b = (results[f'{arm}-{seed}'] for arm in (control, 'D2'))
            contrast = compare(config, a, b)
            paired[str(seed)][f'D2_minus_{control}'] = {'grounding': contrast, 'language': _language_comparison(config, a, b)}
            if control == 'D1':
                main = contrast[PRIMARY]
                design_q[str(seed)] = (main['counts']['trial_only'] + main['counts']['baseline_only']) / main['groups']
    by_arm = {arm: {key: _status(all(scores[f'{arm}-{seed}'][key]['status'] == 'PASS'
                                     for seed in config['training']['seeds'])) for key in (*REQUIRED, 'memorization')}
              for arm in ARMS}
    eligible = all(by_arm['D2'][key] == 'PASS' for key in REQUIRED)
    design = power_design(config, design_q)
    can_open = eligible and design['size'] is not None
    held = 'ELIGIBLE_PENDING_LOCK' if can_open else ('CLOSED_POWER' if eligible else 'CLOSED_DEV_GATE')
    diagnosis = read(checked_ref(frozen['diagnostic']))
    mechanism = diagnosis.get('mechanistic_research', 'UNASSESSED')
    evidence = research(config, results, paired, mechanism)
    path = fresh(args.trajectory)
    write_new(path, {'kind': 'alice.m699.dev-trajectory.v1', 'status': 'PASS', 'freeze': freeze, 'records': records})
    write_new(fresh(args.output), {
        'kind': 'alice.m699.selection.v1', 'status': 'PASS', 'execution': 'PASS', 'freeze': freeze, 'source': ref(args.source),
        'endpoints': endpoints, 'common_step': 1024, 'trajectory': ref(path), 'by_endpoint': scores, 'by_arm': by_arm,
        'paired': paired, 'research': evidence, 'eligible': eligible, 'selected': 'D2' if can_open else None,
        'holdout_status': held, 'holdout_design': {**design, 'locked_group_count': design['size'] if can_open else None},
        'promotion': 'PENDING_HOLDOUT' if can_open else 'FAIL', 'noninferiority': 'PENDING_HOLDOUT' if can_open else 'NOT_EVALUATED',
        'diagnostic': frozen['diagnostic'], 'historical_m652_gate': 'FAIL', 'historical_m698_promotion': 'FAIL',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('freeze', 'source', 'trajectory', 'output'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    parser.add_argument('--receipts', required=True, nargs='+', type=Path)
    select(parser.parse_args())
