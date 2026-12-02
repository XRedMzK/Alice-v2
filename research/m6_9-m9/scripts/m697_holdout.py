"""Seal common-budget endpoints, then evaluate the new factorial holdout."""

import argparse
import os
from pathlib import Path
from time import monotonic, time

from scripts.m695_evaluate import verify_reload_and_causality
from scripts.m696_holdout import _combined_status, _language_comparison, _value_summary
from scripts.m696_statistics import across_seeds
from scripts.m697_evaluate import (
    HOLDOUT_AUTHORIZATION, LOCK_KIND, PRIMARY, compare_paired, evaluate_gates, evaluation_cases, factorial_grounding, readout,
)
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read


ARMS = ('A', 'B', 'C', 'D')
REGULARIZER_CONTROLS = {'B': 'A', 'D': 'C'}
CONTRASTS = {'hard_given_historical': ('A', 'B'), 'hard_given_kl': ('C', 'D'),
             'kl_given_original': ('A', 'C'), 'kl_given_hard': ('B', 'D')}
REQUIRED = ('grounding', 'noninferiority', 'language', 'memorization')
LOCK_FIELDS = ('source', 'source_dev', 'finalist', 'common_step', 'seeds', 'planned_seeds', 'matrix_status', 'endpoints')


def verify_selection(path, config, freeze_pin):
    selection = read(checked_ref(ref(path)))
    planned = config['training']['seeds']
    names = {f'{arm}-{seed}' for arm in ARMS for seed in planned}
    if (len(planned) < 3 or len(set(planned)) != len(planned)
            or selection.get('kind') != 'alice.m697.selection.v1' or selection.get('status') != 'PASS'
            or selection['freeze'] != freeze_pin or selection['source'] != config['source']
            or selection['finalist'] not in REGULARIZER_CONTROLS or selection['common_step'] != 1024
            or selection['seeds'] != planned or selection['planned_seeds'] != planned or selection['matrix_status'] != 'PASS'
            or set(selection['endpoints']) != names):
        raise ValueError('Selection does not identify the full frozen 1024-step factorial matrix')
    source_dev = checked_ref(selection['source_dev'])
    source_receipt = read(source_dev.with_name('receipt.json'))
    if (source_receipt['kind'] != 'alice.m697.source-dev.v1' or source_receipt['source'] != config['source']
            or source_receipt['freeze'] != freeze_pin or read(source_dev)['split'] != 'dev'):
        raise ValueError('Selection does not identify the frozen source development readout')
    inventories = {}
    for name, item in selection['endpoints'].items():
        arm, seed = item['arm'], item['seed']
        receipt = read(checked_ref(item['receipt']))
        if (name != f'{arm}-{seed}' or item['step'] != 1024 or receipt['status'] != 'PASS'
                or receipt['freeze'] != freeze_pin or receipt['arm'] != arm or receipt['seed'] != seed
                or receipt['source'] != config['source'] or receipt['checkpoints']['1024'] != item['checkpoint']
                or receipt['inventories']['1024'] != item['inventory']):
            raise ValueError(f'Endpoint fails checkpoint, optimizer budget or inventory verification for {name}')
        checked_ref(item['checkpoint'])
        inventory_hash = digest(read(checked_ref(item['inventory'])))
        stream = 'hard' if arm in REGULARIZER_CONTROLS else 'original'
        if inventories.setdefault((seed, stream), inventory_hash) != inventory_hash:
            raise ValueError(f'The {stream} inventory differs between regularizers for seed {seed}')
    return selection, ref(source_dev.with_name('receipt.json'))


def lock_endpoints(args):
    from training.m697_protocol import fresh, load_freeze

    config, frozen, _ = load_freeze(args.freeze)
    freeze_pin = ref(args.freeze)
    selection, receipt = verify_selection(args.selection, config, freeze_pin)
    write_new(fresh(args.output), {'kind': LOCK_KIND, 'freeze': freeze_pin, 'selection': ref(args.selection),
                                   'implementation': ref(Path(__file__)), 'source_dev_receipt': receipt,
                                   'holdout_panel': frozen['suites']['holdout'], 'sealed_unix': time(),
                                   **{key: selection[key] for key in LOCK_FIELDS}})


def open_lock(path, config, frozen, freeze_pin):
    pin = ref(path)
    lock = read(checked_ref(pin))
    if (lock['kind'] != LOCK_KIND or lock['freeze'] != freeze_pin or lock['implementation'] != ref(Path(__file__))
            or lock['holdout_panel'] != frozen['suites']['holdout']):
        raise ValueError('Holdout evaluation requires the frozen panel and verified endpoint lock')
    selection, receipt = verify_selection(checked_ref(lock['selection']), config, freeze_pin)
    if lock['source_dev_receipt'] != receipt or any(lock[key] != selection[key] for key in LOCK_FIELDS):
        raise ValueError('The endpoint lock and frozen development selection differ')
    return pin, lock


def analyze(config, lock, subjects, verification):
    source = subjects['source']
    paired_ni = {arm: {} for arm in REGULARIZER_CONTROLS}
    alpha = config['evaluation']['ni_alpha_one_sided']
    margin = config['selection']['four_record_noninferiority_margin']
    seeds = lock['seeds']
    by_seed = {}
    for seed in seeds:
        arms = {arm: subjects[f'{arm}-{seed}'] for arm in ARMS}
        paired = {name: {'grounding': compare_paired(config, arms[left], arms[right]),
                         'language': _language_comparison(config, arms[left], arms[right])}
                  for name, (left, right) in CONTRASTS.items()}
        arm_results = {}
        for arm, observation in arms.items():
            gates = evaluate_gates(config, source, observation)
            statuses = {name: gate['status'] for name, gate in gates.items()}
            if arm in paired_ni:
                contrast = 'hard_given_historical' if arm == 'B' else 'hard_given_kl'
                primary = paired[contrast]['grounding'][PRIMARY]
                paired_ni[arm][seed] = primary
                statuses['noninferiority'] = 'PASS' if primary['noninferiority_pass'] else 'FAIL'
            else:
                statuses['noninferiority'] = 'REFERENCE'
            arm_results[arm] = {'checks': statuses, 'gates': gates,
                                'paired_language_vs_M69': _language_comparison(config, source, observation)}
        by_seed[str(seed)] = {'arms': arm_results, 'contrasts': paired, 'factorial_grounding': factorial_grounding(config, arms)}

    by_arm = {}
    for arm in ARMS:
        readouts = {seed: subjects[f'{arm}-{seed}'] for seed in seeds}
        values = [by_seed[str(seed)]['arms'][arm]['checks'] for seed in seeds]
        criteria = {name: _combined_status([row[name] for row in values], True) for name in REQUIRED}
        criteria['noninferiority'] = criteria['noninferiority'] if arm in paired_ni else 'REFERENCE'
        four = _value_summary(readouts, lambda observation: observation['grounding']['rates'][PRIMARY]['accuracy'])
        language = {key: _value_summary(readouts, lambda observation:
                    observation['language']['independent'][key] - source['language']['independent'][key])
                    for key in ('macro_ce', 'narrative_ce')}
        by_arm[arm] = {'criteria': criteria, 'four_record_seed_spread': four,
                       'independent_ce_delta_seed_spread': language,
                       'paired_four_record_ni': across_seeds(paired_ni[arm], alpha=alpha, margin=margin) if arm in paired_ni else None}
    finalist = lock['finalist']
    if set(verification) != {f'{finalist}-{seed}' for seed in seeds} or any(
            check['status'] != 'PASS' for check in verification.values()):
        promotion = 'FAIL_RELOAD'
    else:
        promotion = _combined_status(by_arm[finalist]['criteria'].values(), True)
    return {'by_seed': by_seed, 'by_arm': by_arm, 'promotion': promotion, 'finalist': finalist,
            'primary_noninferiority': {'metric': PRIMARY, 'comparators': REGULARIZER_CONTROLS, 'margin': margin,
                                      'one_sided_alpha': alpha, 'decision': 'Intersection of the predeclared per-seed '
                                      'claims. Separate simultaneous bounds adjust for seed reuse.'},
            'canary_evidence': source['grounding']['canary_evidence']}


def holdout(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
    from training.m697_protocol import checked_cache, fresh, load_freeze
    from training.m697_training import load_locked

    config, frozen, recipe = load_freeze(args.freeze)
    freeze_pin = ref(args.freeze)
    seal, lock = open_lock(args.lock, config, frozen, freeze_pin)
    settings = config['evaluation']
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    before = checked_cache(config)
    output = fresh(args.output)
    output.mkdir()
    _configure_cuda(settings['bootstrap_seed'])
    monitor, started = _monitor(recipe), monotonic()
    result = {'kind': 'alice.m697.holdout-comparison.v1', 'status': 'FAIL', 'execution': 'FAIL', 'freeze': freeze_pin,
              'lock': seal, 'cache_before': before, 'runtime': _runtime(), 'readouts': {}, 'subjects': {}, 'verification': {},
              'historical_m652_gate': 'FAIL', 'historical_m696_promotion': 'FAIL'}

    def check():
        snapshot = monitor.snapshot()
        if (snapshot['telemetry_status'] != 'nvml' or snapshot['memory_limit_exceeded']
                or monotonic() - started > config['training']['held_wall_s']):
            raise RuntimeError('Holdout exceeded the frozen resource envelope')

    try:
        _start_monitor(monitor, recipe)
        for name, item in {'source': {'checkpoint': lock['source']}, **lock['endpoints']}.items():
            check()
            model, _ = load_locked(checked_ref(item['checkpoint']), device='cuda:0')
            directory = output / name
            inventory = read(checked_ref(item['inventory'])) if 'inventory' in item else None
            observation = readout(model, tokenizer, directory, config, check, split='holdout',
                                  train_inventory=inventory, frozen=lock['holdout_panel'], authorization=HOLDOUT_AUTHORIZATION)
            result['subjects'][name] = {'checkpoint': item['checkpoint'], **observation}
            target = directory / 'result.json'
            write_new(target, result['subjects'][name])
            result['readouts'][name] = ref(target)
            del model
            torch.cuda.empty_cache()
            print(f'{name} completed at {monotonic() - started:.1f}s', flush=True)

        cases = evaluation_cases('holdout', tokenizer, lock['seeds'], frozen=lock['holdout_panel'],
                                 authorization=HOLDOUT_AUTHORIZATION)
        for seed in lock['seeds']:
            name = f'{lock["finalist"]}-{seed}'
            subject = result['subjects'][name]
            model, _ = load_locked(checked_ref(subject['checkpoint']), device='cuda:0')
            result['verification'][name] = verify_reload_and_causality(model, tokenizer, cases,
                                                                       subject['grounding'], settings, check)
            del model
            torch.cuda.empty_cache()
        comparisons = analyze(config, lock, result['subjects'], result['verification'])
        result.update(status='PASS', execution='PASS', comparisons=comparisons, scaling_decision=comparisons['promotion'],
                      common_step=lock['common_step'], finalist=lock['finalist'], matrix_status=lock['matrix_status'])
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(wall_s=monotonic() - started, resources=monitor.stop())
        try:
            after = checked_cache(config)
            result['cache_after'] = after
            if after != before:
                raise ValueError('The qualified Triton cache manifest changed')
        except Exception as error:
            result.update(status='FAIL', execution='FAIL', cache_error=str(error))
            raise
        finally:
            write_new(output / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command, handler, particular in (('lock', lock_endpoints, 'selection'), ('holdout', holdout, 'lock')):
        cli = commands.add_parser(command)
        for field in ('freeze', particular, 'output'):
            cli.add_argument(f'--{field}', type=Path, required=True)
        cli.set_defaults(handler=handler)
    options = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    options.handler(options)
