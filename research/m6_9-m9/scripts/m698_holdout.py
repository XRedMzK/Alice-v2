"""Open only a preregistered M6.9.8 cohort selected by a passed dev gate."""

import argparse
import os
from pathlib import Path
from time import monotonic, time

from scripts.m696_holdout import _language_comparison
from scripts.m696_statistics import across_seeds
from scripts.m698_select import MANDATORY, PRIMARY, _readout, _valid_run, choose_size, eligibility
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m698_protocol import checked_cache, fresh, load_freeze


KIND = 'alice.m698.holdout-lock.v1'


def require_eligibility(selection):
    if (selection.get('kind') != 'alice.m698.selection.v1' or selection.get('status') != 'PASS'
            or selection.get('execution') != 'PASS' or selection.get('selected') != 'D1'
            or selection.get('holdout_status') != 'ELIGIBLE_PENDING_LOCK'
            or selection.get('selection_type') != 'promotable_candidate_pending_holdout'
            or selection.get('promotion') != 'PENDING_HOLDOUT'
            or not selection.get('by_arm', {}).get('D1', {}).get('eligible')):
        raise ValueError('The independent holdout stays closed until D1 passes all dev blockers')


def _approved_selection(path, config, frozen, freeze):
    from scripts.m698_evaluate import evaluate_gates

    selection = read(checked_ref(ref(path)))
    require_eligibility(selection)
    seeds = config['training']['seeds']
    names = {f'{arm}-{seed}' for arm in ('D0', 'D1') for seed in seeds}
    if (selection['freeze'] != freeze or selection['seeds'] != seeds or selection['common_step'] != 1024
            or set(selection['endpoints']) != names):
        raise ValueError('The dev selection is not the frozen paired rectangle')
    source_run = _valid_run(selection['source'], freeze, config)
    if source_run['arm'] != 'source' or source_run['checkpoint'] != config['source']:
        raise ValueError('The gate requires the actual source baseline')
    source = _readout(source_run['dev']['0'], frozen)
    for name, point in selection['endpoints'].items():
        run = _valid_run(point['receipt'], freeze, config)
        if (name != f'{point["arm"]}-{point["seed"]}' or run['arm'] != point['arm'] or run['seed'] != point['seed']
                or run['checkpoint'] != point['checkpoint'] or run['inventory'] != point['inventory']
                or run['dev']['1024'] != point['readout'] or run['verification'] != point['verification']):
            raise ValueError('Endpoint or raw dev receipt differs from the eligibility certificate')
        checked_ref(point['checkpoint'])
        checked_ref(point['inventory'])
        if point['arm'] == 'D1':
            score = _readout(point['readout'], frozen)
            decision = eligibility(evaluate_gates(config, source, score), run['verification'])
            if any(decision[name] != 'PASS' for name in MANDATORY):
                raise ValueError('D1 dev eligibility failed on re-verification')
    design = choose_size(config, {seed: row['grounding'][PRIMARY] for seed, row in selection['paired_dev_D1_minus_D0'].items()})
    if selection['holdout_design'] != {**design, 'locked_group_count': design['size']}:
        raise ValueError('The sealed sample size differs from the preregistered dev-power rule')
    return selection, frozen['suites']['holdout'][str(design['size'])]


def lock_endpoints(args):
    config, frozen, _, _ = load_freeze(args.freeze)
    seal = ref(args.freeze)
    selection, cohort = _approved_selection(args.selection, config, frozen, seal)
    write_new(fresh(args.output), {'kind': KIND, 'status': 'PASS', 'freeze': seal, 'selection': ref(args.selection),
        'implementation': ref(Path(__file__)), 'scope': cohort, 'sealed_unix': time(),
        'source': config['source'], 'endpoints': selection['endpoints'], 'seeds': selection['seeds']})


def _open_lock(path, config, frozen, seal):
    pointer = ref(path)
    lock = read(checked_ref(pointer))
    if (lock['kind'] != KIND or lock['status'] != 'PASS' or lock['freeze'] != seal
            or lock['implementation'] != ref(Path(__file__))):
        raise ValueError('A successful unchanged dev-gate lock is required before accessing the held cohort')
    selection, cohort = _approved_selection(checked_ref(lock['selection']), config, frozen, seal)
    if (lock['scope'] != cohort or lock['source'] != config['source'] or lock['endpoints'] != selection['endpoints']
            or lock['seeds'] != selection['seeds']):
        raise ValueError('The held panel or checkpoint selection changed')
    return pointer, lock


def analyze(config, lock, subjects):
    from scripts.m698_evaluate import compare_paired, evaluate_gates

    source, pairs, by_seed = subjects['source'], {}, {}
    for seed in lock['seeds']:
        original, lexical = (subjects[f'{arm}-{seed}'] for arm in ('D0', 'D1'))
        pair = compare_paired(config, original, lexical)
        pairs[seed] = pair[PRIMARY]
        gates = evaluate_gates(config, source, lexical)
        statuses = {name: gates[name]['status'] for name in ('grounding', 'language', 'generation', 'memorization')}
        statuses['noninferiority'] = 'PASS' if pairs[seed]['noninferiority_pass'] else 'FAIL'
        by_seed[str(seed)] = {'paired_grounding_D1_minus_D0': pair, 'paired_language_D1_minus_D0': _language_comparison(
                              config, original, lexical), 'paired_language_D1_minus_source': _language_comparison(config, source, lexical),
                              'gates': gates, 'statuses': statuses}
    statuses = {key: 'PASS' if all(row['statuses'][key] == 'PASS' for row in by_seed.values()) else 'FAIL'
                for key in ('grounding', 'language', 'generation', 'memorization', 'noninferiority')}
    settings = config['evaluation']
    return {'by_seed': by_seed, 'statuses': statuses, 'primary_noninferiority': across_seeds(pairs,
             alpha=settings['ni_alpha_one_sided'], margin=config['selection']['four_record_noninferiority_margin']),
            'promotion': 'PASS' if all(state == 'PASS' for state in statuses.values()) else 'FAIL'}


def holdout(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m698_evaluate import HOLDOUT_AUTHORIZATION, readout
    from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
    from training.m698_training import load_locked

    config, frozen, _, recipe = load_freeze(args.freeze)
    seal = ref(args.freeze)
    pointer, lock = _open_lock(args.lock, config, frozen, seal)
    settings = {**config['evaluation'], 'holdout_groups': lock['scope']['groups']}
    evaluation = {**config, 'evaluation': settings}
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    _configure_cuda(settings['bootstrap_seed'])
    cache = checked_cache(config)
    output = fresh(args.output)
    output.mkdir()
    monitor, started = _monitor(recipe), monotonic()
    report = {'kind': 'alice.m698.holdout-comparison.v1', 'status': 'FAIL', 'execution': 'FAIL',
              'freeze': seal, 'lock': pointer, 'subjects': {}, 'raw_receipts': {}, 'runtime': _runtime(), 'cache_before': cache,
              'historical_m652_gate': 'FAIL', 'historical_m697_promotion': 'FAIL'}

    def check():
        state = monitor.snapshot()
        if (state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded']
                or monotonic() - started > config['training']['held_wall_s']):
            raise RuntimeError('M6.9.8 held evaluation exceeded the CUDA telemetry, memory or duration envelope')

    try:
        _start_monitor(monitor, recipe)
        for name, endpoint in {'source': {'checkpoint': lock['source']}, **lock['endpoints']}.items():
            check()
            directory = output/name
            model, _ = load_locked(checked_ref(endpoint['checkpoint']))
            inventory = read(checked_ref(endpoint['inventory'])) if 'inventory' in endpoint else None
            observation = readout(model, tokenizer, directory, evaluation, check, split='holdout', train_inventory=inventory,
                                  frozen=lock['scope'], authorization=HOLDOUT_AUTHORIZATION)
            observation['checkpoint'] = endpoint['checkpoint']
            write_new(directory/'result.json', observation)
            report['subjects'][name] = observation
            report['raw_receipts'][name] = ref(directory/'result.json')
            del model
            torch.cuda.empty_cache()
            print(f'{name} completed at {monotonic()-started:.1f}s', flush=True)
        comparisons = analyze(evaluation, lock, report['subjects'])
        report.update(status='PASS', execution='PASS', comparison=comparisons, scaling_decision=comparisons['promotion'])
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report.update(cache_after=checked_cache(config), resources=monitor.stop(), wall_s=monotonic()-started)
        if report['cache_after'] != cache:
            report.update(status='FAIL', execution='FAIL', scaling_decision='FAIL_CACHE')
        write_new(output/'result.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for action, specific in (('lock', 'selection'), ('holdout', 'lock')):
        command = sub.add_parser(action)
        for key in ('freeze', 'output', specific):
            command.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    (lock_endpoints if args.command == 'lock' else holdout)(args)
