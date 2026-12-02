"""Lock a powered confirmation cohort only after the unchanged D2 dev gate passes."""

import argparse
import os
from pathlib import Path
from time import monotonic

from scripts.m696_holdout import _language_comparison
from scripts.m696_statistics import across_seeds
from scripts.m699_select import PRIMARY, REQUIRED, compare, gates, readout as read_dev
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m699_protocol import checked_cache, fresh, load_freeze


KIND = 'alice.m699.holdout-lock.v1'


def require_development_lock(selection):
    if (selection.get('kind') != 'alice.m699.selection.v1' or selection.get('execution') != 'PASS'
            or selection.get('status') != 'PASS' or selection.get('selected') != 'D2' or not selection.get('eligible')
            or selection.get('promotion') != 'PENDING_HOLDOUT' or selection.get('holdout_status') != 'ELIGIBLE_PENDING_LOCK'
            or not selection.get('holdout_design', {}).get('locked_group_count')
            or any(selection.get('by_arm', {}).get('D2', {}).get(key) != 'PASS' for key in REQUIRED)):
        raise ValueError('The existing and extended holdout stay closed until eligible, powered D2 dev lock')


def _approved(path, config, frozen, freeze):
    pointer = ref(path)
    selection = read(checked_ref(pointer))
    require_development_lock(selection)
    seeds = config['training']['seeds']
    if selection['freeze'] != freeze or set(selection['endpoints']) != {
            f'{arm}-{seed}' for arm in ('D0', 'D1', 'D2') for seed in seeds}:
        raise ValueError('Incomplete or mismatched reproduction rectangle')
    design = selection['holdout_design']
    proposed = design['locked_group_count']
    qualifying = [n for n in config['evaluation']['holdout_group_options']
                  if design['candidate_sizes'][str(n)]['joint_lower'] >= config['evaluation']['power_target']]
    if not qualifying or proposed != design['size'] or proposed != qualifying[0]:
        raise ValueError('Held group count differs from the frozen power rule')
    source = read(checked_ref(selection['source']))
    before = read_dev(source['dev']['0'], frozen)
    for name, point in selection['endpoints'].items():
        run = read(checked_ref(point['receipt']))
        if (run['status'] != 'PASS' or run['freeze'] != freeze or run['checkpoint'] != point['checkpoint']
                or run['inventory'] != point['inventory'] or run['verification'] != point['verification']
                or run['dev']['1024'] != point['readout'] or name != f'{run["arm"]}-{run["seed"]}'):
            raise ValueError('A locked endpoint receipt changed')
        if run['arm'] == 'D2':
            observation = read_dev(point['readout'], frozen)
            tested = gates(config, before, observation, run['verification'])
            if any(tested[key]['status'] != 'PASS' for key in REQUIRED):
                raise ValueError('Dev eligibility could not be reproduced from the sealed D2 readout')
    return pointer, selection, frozen['suites']['holdout'][str(proposed)]


def lock_endpoints(args):
    config, frozen, _, _, _ = load_freeze(args.freeze)
    seal = ref(args.freeze)
    pointer, selection, cohort = _approved(args.selection, config, frozen, seal)
    write_new(fresh(args.output), {'kind': KIND, 'status': 'PASS', 'freeze': seal, 'selection': pointer,
        'scope': cohort, 'implementation': ref(Path(__file__)), 'endpoints': selection['endpoints'], 'source': config['source']})


def _open_lock(path, config, frozen, seal):
    pointer = ref(path)
    lock = read(checked_ref(pointer))
    if (lock.get('kind') != KIND or lock.get('status') != 'PASS' or lock.get('freeze') != seal
            or lock.get('implementation') != ref(Path(__file__))):
        raise ValueError('A successful unchanged D2 lock is required before reading the held cohort')
    _, selected, cohort = _approved(checked_ref(lock['selection']), config, frozen, seal)
    if (lock['scope'] != cohort or lock['endpoints'] != selected['endpoints'] or lock['source'] != config['source']):
        raise ValueError('The frozen holdout and endpoint pointers changed after the lock')
    return pointer, lock


def analyze(config, lock, subjects):
    pairs, scored = {}, {}
    for seed in config['training']['seeds']:
        endpoints = {arm: subjects[f'{arm}-{seed}'] for arm in ('D0', 'D1', 'D2')}
        contrasts = {arm: compare(config, endpoints[arm], endpoints['D2']) for arm in ('D1', 'D0')}
        pairs[str(seed)] = contrasts['D1'][PRIMARY]
        checked = gates(config, subjects['source'], endpoints['D2'], lock['endpoints'][f'D2-{seed}']['verification'])
        flags = {key: checked[key]['status'] for key in (*REQUIRED, 'memorization')}
        flags['noninferiority'] = 'PASS' if pairs[str(seed)]['noninferiority_pass'] else 'FAIL'
        scored[str(seed)] = {'D2_minus_D1': contrasts['D1'], 'D2_minus_D0': contrasts['D0'], 'checks': checked,
                             'D2_minus_D1_language': _language_comparison(config, endpoints['D1'], endpoints['D2']),
                             'statuses': flags}
    final = {key: 'PASS' if all(point['statuses'][key] == 'PASS' for point in scored.values()) else 'FAIL'
             for key in next(iter(scored.values()))['statuses']}
    simultaneous = across_seeds(pairs, alpha=config['evaluation']['ni_alpha_one_sided'],
                                margin=config['selection']['four_record_noninferiority_margin'])
    return {'by_seed': scored, 'statuses': final, 'primary_noninferiority': simultaneous,
            'promotion': 'PASS' if all(value == 'PASS' for value in final.values()) else 'FAIL'}


def evaluate(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m699_evaluate import HOLDOUT_AUTHORIZATION, materialize_held, readout
    from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
    from training.m699_checkpoint import load_locked

    config, frozen, _, recipe, _ = load_freeze(args.freeze)
    seal = ref(args.freeze)
    pointer, lock = _open_lock(args.lock, config, frozen, seal)
    output = fresh(args.output)
    output.mkdir()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    panel = materialize_held(lock['scope'], tokenizer, config['training']['seeds'], output/'scored-inputs.json',
                                authorization=HOLDOUT_AUTHORIZATION)
    config = {**config, 'evaluation': {**config['evaluation'], 'holdout_groups': panel['groups']}}
    _configure_cuda(config['evaluation']['bootstrap_seed'])
    cache = checked_cache(config)
    monitor, start = _monitor(recipe), monotonic()
    result = {'kind': 'alice.m699.holdout-result.v1', 'status': 'FAIL', 'execution': 'FAIL', 'freeze': seal,
              'lock': pointer, 'cohort': panel, 'subjects': {}, 'cache_before': cache, 'runtime': _runtime()}

    def check():
        state = monitor.snapshot()
        if (state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded']
                or monotonic() - start > config['training']['held_wall_s']):
            raise RuntimeError('M6.9.9 held readout exceeded the frozen runtime envelope')

    try:
        _start_monitor(monitor, recipe)
        observations = {}
        for name, point in {'source': {'checkpoint': config['source']}, **lock['endpoints']}.items():
            model, _ = load_locked(checked_ref(point['checkpoint']))
            owned = read(checked_ref(point['inventory'])) if 'inventory' in point else None
            directory = output/name
            observation = readout(model, tokenizer, directory, config, check, split='holdout', train_inventory=owned,
                                  frozen=panel, authorization=HOLDOUT_AUTHORIZATION)
            write_new(directory/'result.json', observation)
            result['subjects'][name] = ref(directory/'result.json')
            observations[name] = observation
            del model
            torch.cuda.empty_cache()
            print(f'{name} held at {monotonic()-start:.1f}s', flush=True)
        outcome = analyze(config, lock, observations)
        result.update(status='PASS', execution='PASS', comparison=outcome, promotion=outcome['promotion'])
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        result.update(cache_after=checked_cache(config), resources=monitor.stop(), wall_s=monotonic()-start)
        if result['cache_after'] != cache:
            result.update(status='FAIL', execution='FAIL', promotion='FAIL_CACHE')
        write_new(output/'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action, action_arg in (('lock', 'selection'), ('evaluate', 'lock')):
        command = sub.add_parser(action)
        for key in ('freeze', 'output', action_arg):
            command.add_argument(f'--{key}', required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    (lock_endpoints if args.action == 'lock' else evaluate)(args)
