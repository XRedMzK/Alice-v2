"""Seal the M6.9.6 endpoint rectangle before opening its primary held set."""

import argparse
from collections import defaultdict
from itertools import combinations
import math
import os
from pathlib import Path
from statistics import mean, stdev
from time import monotonic, time

import numpy as np

from scripts.m695_evaluate import verify_reload_and_causality
from scripts.m696_evaluate import LOCK_KIND, compare_language, compare_paired, evaluate_gates, readout
from scripts.m696_statistics import across_seeds
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read


ARMS = ('A', 'B', 'C', 'D')
REQUIRED = ('grounding', 'noninferiority', 'language', 'memorization')


def verify_selection(path, config, freeze_pin):
    selection_path = checked_ref(ref(path))
    selection = read(selection_path)
    planned = config['training']['seeds']
    seeds = selection['seeds']
    step = selection['common_step']
    names = {f'{arm}-{seed}' for seed in seeds for arm in ARMS}
    matrix = 'PASS' if seeds == planned else 'BLOCKED_MISSING_SEEDS'
    if (selection.get('kind') != 'alice.m696.selection.v1' or selection.get('status') != 'PASS'
            or selection['freeze'] != freeze_pin
            or selection['source'] != config['source'] or selection['finalist'] not in ARMS
            or step not in config['training']['readouts'] or not seeds or seeds != planned[:len(seeds)]
            or selection['planned_seeds'] != planned or selection['matrix_status'] != matrix
            or set(selection['endpoints']) != names):
        raise ValueError('Selection does not match its locked source, planned seeds or equal-budget matrix')
    source_dev = checked_ref(selection['source_dev'])
    source_receipt = read(source_dev.with_name('receipt.json'))
    if (source_receipt['kind'] != 'alice.m696.source-dev.v1' or source_receipt['source'] != config['source']
            or source_receipt['freeze'] != freeze_pin or read(source_dev)['split'] != 'dev'):
        raise ValueError('Selection does not identify the frozen development source result')
    canary = read(checked_ref(selection['canary']))
    if (canary['freeze'] != freeze_pin or canary.get('kind') != 'alice.m696.synthetic-canary.v1'
            or canary.get('main_weights_exposed') is not False):
        raise ValueError('Canary report does not identify the independent frozen probe')
    inventories = {}
    for name, item in selection['endpoints'].items():
        arm, seed = item['arm'], item['seed']
        receipt = read(checked_ref(item['receipt']))
        if (name != f'{arm}-{seed}' or item['step'] != step or receipt['status'] != 'PASS'
                or receipt['freeze'] != freeze_pin or receipt['arm'] != arm or receipt['seed'] != seed
                or receipt['source'] != config['source']
                or receipt['checkpoints'][str(step)] != item['checkpoint']
                or receipt['inventories'][str(step)] != item['inventory']):
            raise ValueError(f'Selected checkpoint or training inventory differs for {name}')
        checked_ref(item['checkpoint'])
        inventory = read(checked_ref(item['inventory']))
        if inventories.setdefault(seed, digest(inventory)) != digest(inventory):
            raise ValueError(f'Expected identical grounding inventory across the arms for seed {seed}')
    return selection


def lock_endpoints(args):
    from training.m696_protocol import fresh, load_freeze

    config, _, _ = load_freeze(args.freeze)
    freeze_pin = ref(args.freeze)
    selection = verify_selection(args.selection, config, freeze_pin)
    fields = ('source', 'source_dev', 'finalist', 'common_step', 'seeds', 'planned_seeds', 'matrix_status', 'endpoints', 'canary')
    receipt = checked_ref(selection['source_dev']).with_name('receipt.json')
    write_new(fresh(args.output), {'kind': LOCK_KIND, 'freeze': freeze_pin, 'selection': ref(args.selection),
                                   'implementation': ref(Path(__file__)), 'source_dev_receipt': ref(receipt),
                                   'sealed_unix': time(),
                                   **{key: selection[key] for key in fields}})


def open_lock(path, config, freeze_pin):
    require = ref(path)
    lock = read(checked_ref(require))
    if (lock['kind'] != LOCK_KIND or lock['freeze'] != freeze_pin
            or lock['implementation'] != ref(Path(__file__))):
        raise ValueError('Holdout requires the endpoint seal and exact evaluator implementation')
    checked_ref(lock['source_dev_receipt'])
    selection = verify_selection(checked_ref(lock['selection']), config, freeze_pin)
    if any(lock[key] != selection[key] for key in ('source', 'source_dev', 'finalist', 'common_step', 'seeds', 'planned_seeds',
                                                   'matrix_status', 'endpoints', 'canary')):
        raise ValueError('Sealed outcomes diverge from their verified dev selection or training receipts')
    return require, lock


def _value_summary(whole, select):
    values = [select(value) for value in whole.values()]
    return {'by_seed': {str(seed): value for seed, value in zip(whole, values, strict=True)},
            'mean': mean(values), 'range': [min(values), max(values)],
            'sample_stdev': stdev(values) if len(values) > 1 else None}


def _combined_status(states, complete):
    if 'FAIL' in states:
        return 'FAIL'
    if 'BLOCKED' in states or not complete:
        return 'BLOCKED'
    return 'PASS'


def _archive_language(config, before, after):
    """Pair and resample archived language windows by their recorded family IDs."""
    settings = config['evaluation']
    rng = np.random.default_rng(settings['bootstrap_seed'])
    left, right = (read(checked_ref(subject['language']['records'])) for subject in (before, after))
    if left['frozen_plan'] != right['frozen_plan']:
        raise ValueError('Archived language comparisons require the same validation plan')

    def paired_field(kind, panels):
        names = ('panel', 'doc_id', 'group_id', 'domain', 'input_start', 'target_start', 'targets')
        outcomes = [[row for row in report[kind]['window_records'] if row['panel'] in panels]
                    for report in (left, right)]
        families = defaultdict(lambda: defaultdict(lambda: np.zeros(2)))
        for a, b in zip(*outcomes, strict=True):
            if any(a[key] != b[key] for key in names):
                raise ValueError('Archived language windows differ in family, identity or targets')
            families[a['group_id']][a['panel']] += (b['nll_sum'] - a['nll_sum'], a['targets'])
        signatures = defaultdict(list)
        empty = np.zeros(2)
        for values in families.values():
            signatures[tuple(sorted(values))].append([values.get(panel, empty) for panel in panels])
        samples = np.zeros((settings['bootstrap_replicates'], len(panels), 2))
        point = np.zeros((len(panels), 2))
        for family_rows in signatures.values():
            cluster = np.asarray(family_rows)
            point += cluster.sum(axis=0)
            choices = rng.integers(len(cluster), size=(len(samples), len(cluster)))
            samples += cluster[choices].sum(axis=1)
        return point, samples, {'families': len(families), 'family_signature_counts': {
            '+'.join(signature): len(rows) for signature, rows in signatures.items()}}

    def interval(point, samples, expected):
        if not math.isclose(point, expected, abs_tol=1e-10):
            raise ValueError('The archived source-cluster point estimate differs from the original language metric')
        return {'delta_nats': float(point), 'percentile_95ci': np.quantile(samples, (.025, .975)).tolist()}

    panels = left['ordinary']['selection_panels']
    if panels != right['ordinary']['selection_panels']:
        raise ValueError('Archived validation selections differ')
    p, s, ordinary = paired_field('ordinary', panels)
    metrics = {'macro_ce': interval(np.mean(p[:, 0] / p[:, 1]), np.mean(s[:, :, 0] / s[:, :, 1], axis=1),
                                  right['macro_ce'] - left['macro_ce'])}
    for domain in ('ru', 'en', 'code'):
        indices = [i for i, panel in enumerate(panels) if panel.startswith(f'id_{domain}_')]
        p_domain, samples_domain = p[indices].sum(axis=0), s[:, indices].sum(axis=1)
        metrics[domain] = interval(p_domain[0] / p_domain[1], samples_domain[:, 0] / samples_domain[:, 1],
                                   right['by_domain'][domain] - left['by_domain'][domain])
    p, s, narrative = paired_field('narrative', ('narrative_ru', 'narrative_en'))
    metrics['narrative_ce'] = interval(np.mean(p[:, 0] / p[:, 1]), np.mean(s[:, :, 0] / s[:, :, 1], axis=1),
                                       right['narrative_ce'] - left['narrative_ce'])
    return {'metrics': metrics, 'ordinary': ordinary, 'narrative': narrative,
            'method': 'Paired bootstrap of whole historical group_id families stratified by shared panel coverage. '
                      'All family windows move together across domains/positions. Singleton strata stay fixed.'}


def _language_comparison(config, before, after):
    return {**compare_language(config, before, after), 'archived': _archive_language(config, before, after)}


def analyze(config, lock, subjects, strict_reload, canary):
    alpha = config['evaluation']['ni_alpha_one_sided']
    margin = config['selection']['four_record_noninferiority_margin']
    canary_state = canary.get('memorization_gate', 'BLOCKED') if canary.get('status') == 'PASS' else 'BLOCKED'
    canary_state = canary_state if canary_state in ('PASS', 'FAIL') else 'BLOCKED'
    complete = lock['matrix_status'] == 'PASS'
    results = {'by_seed': {}, 'by_arm': {}, 'canary': {'artifact': lock['canary'], 'status': canary_state,
                                                       'reported_gate': canary.get('memorization_gate')}}
    ni = {arm: {} for arm in ARMS}
    for seed in lock['seeds']:
        arms = {arm: subjects[f'{arm}-{seed}'] for arm in ARMS}
        baseline = arms['D']
        data = {'arms': {}, 'paired_vs_D': {}, 'paired_other': {}}
        for arm, arm_subject in arms.items():
            gates = evaluate_gates(config, subjects['source'], arm_subject)
            comparison = compare_paired(config, baseline, arm_subject)
            ni[arm][seed] = comparison['multi/4_verified/both_full']
            inventory = gates['memorization']['status']
            checks = {'grounding': gates['grounding']['status'],
                      'noninferiority': 'PASS' if ni[arm][seed]['noninferiority_pass'] else 'FAIL',
                      'language': gates['language']['status'], 'generation': gates['generation']['status'],
                      'memorization': _combined_status((inventory, canary_state), True)}
            data['paired_vs_D'][arm] = {'grounding': comparison, 'language': _language_comparison(config, baseline, arm_subject)}
            data['arms'][arm] = {'checks': checks, 'gates': gates, 'paired_language_vs_M69': _language_comparison(config,
                                  subjects['source'], arm_subject)}
        for a, b in combinations(('A', 'B', 'C'), 2):
            data['paired_other'][f'{b}_minus_{a}'] = {
                'grounding': compare_paired(config, arms[a], arms[b]),
                'language': _language_comparison(config, arms[a], arms[b])}
        results['by_seed'][str(seed)] = data

    for arm in ARMS:
        seed_rows = {seed: results['by_seed'][str(seed)]['arms'][arm] for seed in lock['seeds']}
        states = {name: _combined_status([row['checks'][name] for row in seed_rows.values()], complete) for name in REQUIRED}
        readouts = {seed: subjects[f'{arm}-{seed}'] for seed in lock['seeds']}
        four = _value_summary(readouts, lambda value: value['grounding']['rates']['multi/4_verified/both_full']['accuracy'])
        source = subjects['source']['language']['independent']
        language = {key: _value_summary(readouts, lambda value: value['language']['independent'][key] - source[key])
                    for key in ('macro_ce', 'narrative_ce')}
        results['by_arm'][arm] = {'criteria': states, 'four_record_seed_spread': four,
                                  'independent_CE_delta_seed_spread': language,
                                  'paired_four_record_ni': across_seeds(ni[arm], alpha=alpha, margin=margin)}

    selected = lock['finalist']
    criterion = results['by_arm'][selected]['criteria']
    if not complete:
        promotion = 'BLOCKED_MISSING_SEEDS'
    elif (set(strict_reload) != {f'{selected}-{seed}' for seed in lock['seeds']}
          or any(item['status'] != 'PASS' for item in strict_reload.values())):
        promotion = 'FAIL_RELOAD'
    else:
        promotion = _combined_status(criterion.values(), complete)
    results.update(promotion=promotion, finalist=selected,
                   noninferiority_definition='At least one failed predeclared seed withholds promotion. The per-seed '
                                             'one-sided CI lower bound must exceed minus the margin versus D. '
                                             'The joint claim uses an intersection-union rule. The separately '
                                             'reported simultaneous bounds apply Bonferroni across seeds and do '
                                             'not treat test groups re-used across seeds as independent.')
    return results


def _load(path, *, source=False):
    from training.m69_training import load_pilot
    from training.m696_training import load_locked

    if source:
        return load_pilot(path, 'cuda:0')[0]
    loaded = load_locked(path, 'cuda:0')
    return loaded[0] if isinstance(loaded, tuple) else loaded


def holdout(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
    from training.m696_data import build_cases
    from training.m696_protocol import checked_cache, fresh, load_freeze

    config, frozen, recipe = load_freeze(args.freeze)
    freeze_pin = ref(args.freeze)
    seal, lock = open_lock(args.lock, config, freeze_pin)
    # Verify selection, fold identity, canary and every checkpoint before constructing holdout prompts.
    canary = read(checked_ref(lock['canary']))
    settings = config['evaluation']
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    prior = checked_cache(config)
    output = fresh(args.output)
    output.mkdir()
    _configure_cuda(settings['bootstrap_seed'])
    monitor = _monitor(recipe)
    start = monotonic()
    result = {'kind': 'alice.m696.holdout-comparison.v1', 'status': 'FAIL', 'freeze': freeze_pin, 'lock': seal,
              'cache_before': prior, 'runtime': _runtime(), 'readouts': {}, 'subjects': {}, 'verification': {},
              'historical_m652_gate': 'FAIL', 'historical_m695_decision': 'FAIL'}

    def check():
        snapshot = monitor.snapshot()
        if (snapshot['telemetry_status'] != 'nvml' or snapshot['memory_limit_exceeded']
                or monotonic() - start > config['training']['held_wall_s']):
            raise RuntimeError('M6.9.6 holdout exceeded its frozen resource envelope')

    try:
        _start_monitor(monitor, recipe)
        for name, item in {'source': {'checkpoint': lock['source']}, **lock['endpoints']}.items():
            check()
            model = _load(checked_ref(item['checkpoint']), source=name == 'source')
            directory = output / name
            inventory = read(checked_ref(item['inventory'])) if 'inventory' in item else None
            audit = readout(model, tokenizer, directory, config, check, split='holdout', compact=False,
                            train_inventory=inventory, frozen=frozen['suites']['holdout'])
            result['subjects'][name] = {'checkpoint': item['checkpoint'], **audit}
            target = directory / 'result.json'
            write_new(target, result['subjects'][name])
            result['readouts'][name] = ref(target)
            del model
            torch.cuda.empty_cache()
            print(f'{name} completed at {monotonic() - start:.1f}s', flush=True)

        cases = tuple(case for case in build_cases('holdout', tokenizer) if case.view in set(settings['generation_views']))
        for seed in lock['seeds']:
            name = f'{lock["finalist"]}-{seed}'
            subject = result['subjects'][name]
            model = _load(checked_ref(subject['checkpoint']))
            result['verification'][name] = verify_reload_and_causality(model, tokenizer, cases,
                                                                       subject['grounding'], settings, check)
            del model
            torch.cuda.empty_cache()
        analysis = analyze(config, lock, result['subjects'], result['verification'], canary)
        result.update(status='PASS', comparisons=analysis, scaling_decision=analysis['promotion'],
                      execution='PASS', common_step=lock['common_step'], finalist=lock['finalist'],
                      matrix_status=lock['matrix_status'])
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        after = checked_cache(config)
        result.update(wall_s=monotonic() - start, resources=monitor.stop(), cache_after=after)
        if after != prior:
            result.update(status='FAIL', execution='FAIL', error='The qualified Triton cache manifest changed')
        write_new(output / 'result.json', result)
        if after != prior:
            raise ValueError(result['error'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command, handler, particular in (('lock', lock_endpoints, 'selection'), ('holdout', holdout, 'lock')):
        CLI = commands.add_parser(command)
        for field in ('freeze', particular, 'output'):
            CLI.add_argument(f'--{field}', type=Path, required=True)
        CLI.set_defaults(handler=handler)
    options = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    options.handler(options)
