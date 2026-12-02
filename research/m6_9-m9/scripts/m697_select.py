"""Verify equal-budget trajectories and select the hard arm using development data."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m697_protocol import checked_cache, fresh, load_freeze


def source_dev(args, config, frozen, recipe):
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m697_evaluate import readout
    from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
    from training.m697_training import load_locked

    output = fresh(args.output)
    output.mkdir()
    cache, runtime = checked_cache(config), _runtime()
    _configure_cuda(config['training']['seeds'][0])
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    monitor, started = _monitor(recipe), monotonic()

    def check():
        state = monitor.snapshot()
        if state['memory_limit_exceeded'] or state['telemetry_status'] != 'nvml' or monotonic() - started > 360:
            raise RuntimeError('Source evaluation exceeded the CUDA telemetry, memory or duration envelope')

    try:
        _start_monitor(monitor, recipe)
        model, _ = load_locked(checked_ref(config['source']))
        score = readout(model, tokenizer, output, config, check, frozen=frozen['suites']['dev'])
        write_new(output/'result.json', score)
    finally:
        write_new(output/'receipt.json', {'kind': 'alice.m697.source-dev.v1', 'freeze': ref(args.freeze),
            'source': config['source'], 'runtime': runtime, 'cache_before': cache,
            'cache_after': checked_cache(config), 'resources': monitor.stop(), 'wall_s': monotonic() - started})


def records(pin):
    return [json.loads(line) for line in checked_ref(pin).read_text().splitlines()]


def verify_arm(config, frozen, arm, seed, run):
    from training.m694_training import learning_rate
    from training.m697_protocol import ROOT

    train = config['training']
    recipe = read(ROOT / train['source_recipe'])['training']
    stream, regularizer = train['arms'][arm]['stream'], train['arms'][arm]['regularizer']
    ground = frozen['schedules'][str(seed)]['grounding'][stream]
    replay = frozen['schedules'][str(seed)]['replay'][regularizer]
    schedule, updates = records(run['schedule']), records(run['metrics'])
    if (run['updates'] != train['updates'] or len(schedule) != train['updates'] or len(updates) != train['updates']
            or run['stream'] != stream or run['regularizer'] != regularizer or run['exploratory_focus'] is not None
            or run['teacher_unchanged'] is not (True if regularizer == 'reference_kl' else None)
            or run['cache_before'] != run['cache_after']):
        raise ValueError(f'Wrong training conditions for {arm}-{seed}')
    for item, planned, natural, update in zip(schedule, records(ground['records']), records(replay['records']), updates, strict=True):
        step = planned['step']
        if (item != {**planned, 'replay': natural} or update['step'] != step
                or update['learning_rate'] != learning_rate(step, recipe['peak_lr'], recipe)):
            raise ValueError(f'Unmatched packet or AdamW schedule in {arm}-{seed} step {step}')
    for step, packet in ground['endpoints'].items():
        if run['token_counts'][step]['grounding'] != packet['targets']:
            raise ValueError(f'The recorded token budget differs for {arm}-{seed} step {step}')
    return {'grounding': ground['records'], 'replay': replay['records'], 'lr_matches': True,
            'optimizer_updates': len(updates), 'targets': ground['endpoints'][str(train['updates'])]['targets']}


def _rate(report, key):
    return report['grounding']['rates'][key]['accuracy']


def conditional_probe(config, finalist, panels, seeds):
    from scripts.m697_evaluate import critical_metric

    baseline = {'B': 'A', 'D': 'C'}[finalist]
    effects = {}
    for name, target in (('hard_key', 'similar_key_four'), ('hard_value', 'ru_novel_simple')):
        key = critical_metric(target)
        differences = {str(seed): _rate(panels[f'{finalist}-{seed}'], key) - _rate(panels[f'{baseline}-{seed}'], key)
                       for seed in seeds}
        effects[name] = {'dev_contrast_by_seed': differences, 'mean_delta': mean(differences.values()), 'metric': key}
    floor = config['selection']['ablation_min_effect']
    acquired = [name for name, values in effects.items() if values['mean_delta'] >= floor]
    focus = next(name for name in effects if name not in acquired) if len(acquired) == 1 else None
    return {'status': 'TRIGGERED' if focus else 'NOT_TRIGGERED', 'focus': focus, 'effects': effects,
            'arm': finalist, 'matched_original': baseline, 'minimum_gain': floor, 'seed': seeds[0]}


def selection(args, config, frozen):
    from scripts.m697_evaluate import critical_metric, evaluate_gates

    source = read(checked_ref(ref(args.source_dev)))
    freeze_pin = ref(args.freeze)
    source_receipt = read(args.source_dev.with_name('receipt.json'))
    if (source['split'] != 'dev' or source['panel'] != frozen['suites']['dev'] or source_receipt['freeze'] != freeze_pin
            or source_receipt['source'] != config['source']):
        raise ValueError('Expected the source M6.9 readout on frozen development cases')
    training = config['training']
    seeds, updates = training['seeds'], training['updates']
    step = str(updates)
    runs, receipts = {}, {}
    for filename in args.receipts:
        pin = ref(filename)
        run = read(checked_ref(pin))
        key = f'{run["arm"]}-{run["seed"]}'
        if (run['kind'] != 'alice.m697.training-result.v1' or run['status'] != 'PASS' or run['freeze'] != freeze_pin
                or run['source'] != config['source'] or key in runs
                or set(run['dev']) != {str(point) for point in training['readouts']}):
            raise ValueError('Training receipt does not identify a complete frozen trajectory')
        runs[key], receipts[key] = run, pin
    expected = [f'{arm}-{seed}' for seed in seeds for arm in 'ABCD']
    if set(runs) != set(expected):
        raise ValueError('The main matrix requires every predeclared arm/seed combination')
    matched, dev, endpoints, final_panels = {}, {}, {}, {}
    for name in expected:
        run = runs[name]
        matched[name] = verify_arm(config, frozen, run['arm'], run['seed'], run)
        dev[name] = {}
        for point, pointer in run['dev'].items():
            panel = read(checked_ref(pointer))
            if panel['panel'] != source['panel']:
                raise ValueError(f'{name} evaluated the wrong development panel at {point}')
            dev[name][point] = evaluate_gates(config, source, panel)
            if point == step:
                final_panels[name] = panel
        endpoints[name] = {'arm': run['arm'], 'seed': run['seed'], 'step': updates, 'receipt': receipts[name],
                           'inventory': run['inventories'][step], 'checkpoint': run['checkpoints'][step]}
        checked_ref(endpoints[name]['checkpoint'])
        checked_ref(endpoints[name]['inventory'])
    critical = config['selection']['critical_floors']

    def rank(arm):
        gates = [dev[f'{arm}-{seed}'][step] for seed in seeds]
        worst = max(max(0, floor - _rate(final_panels[f'{arm}-{seed}'], critical_metric(name)))
                    for name, floor in critical.items() for seed in seeds)
        return (sum(gate['grounding']['status'] != 'PASS' for gate in gates),
                sum(gate['language']['status'] != 'PASS' for gate in gates), worst,
                sum(gate['memorization']['checks']['operational_inventory_hits']['value'] for gate in gates),
                sum(gate['generation']['status'] != 'PASS' for gate in gates),
                max(max(0.0, *(value['value'] for key, value in gate['language']['checks'].items()
                               if key.endswith(('macro_ce', 'narrative_ce')))) for gate in gates), arm != 'D')

    ranks = {arm: rank(arm) for arm in ('B', 'D')}
    finalist = min(ranks, key=ranks.__getitem__)
    probe = conditional_probe(config, finalist, final_panels, seeds)
    write_new(fresh(args.output), {'kind': 'alice.m697.selection.v1', 'status': 'PASS', 'freeze': freeze_pin,
        'source': config['source'], 'source_dev': ref(args.source_dev), 'common_step': updates, 'finalist': finalist,
        'seeds': seeds, 'planned_seeds': seeds, 'matrix_status': 'PASS', 'endpoints': endpoints,
        'matched': matched, 'dev_gates': dev, 'ranks': ranks, 'conditional_probe': probe})


def ablation(args, config):
    selection = read(checked_ref(ref(args.selection)))
    probe, pointer = selection['conditional_probe'], ref(args.probe)
    receipt = read(checked_ref(pointer))
    step = str(config['selection']['ablation_steps'])
    if (probe['status'] != 'TRIGGERED' or receipt['status'] != 'PASS' or receipt['arm'] != probe['arm']
            or receipt['seed'] != probe['seed'] or receipt['exploratory_focus'] != probe['focus']
            or receipt['updates'] != int(step) or receipt['freeze'] != selection['freeze']):
        raise ValueError('Expected the frozen matched conditional probe')
    rows = {'focused': receipt}
    for label, arm in (('hard', probe['arm']), ('original', probe['matched_original'])):
        rows[label] = read(checked_ref(selection['endpoints'][f'{arm}-{probe["seed"]}']['receipt']))
    from scripts.m697_evaluate import critical_metric
    outcomes = {}
    for label, row in rows.items():
        report = read(checked_ref(row['dev'][step]))
        outcomes[label] = {'readout': row['dev'][step], 'targets': row['token_counts'][step],
            'rates': {name: report['grounding']['rates'][critical_metric(target)] for name, target in (
                ('similar_key_four', 'similar_key_four'), ('ru_novel_simple', 'ru_novel_simple'))}}
    write_new(fresh(args.output), {'kind': 'alice.m697.conditional-ablation.v1', 'status': 'PASS',
        'selection': ref(args.selection), 'probe': pointer, 'design': probe, 'step': int(step), 'dev': outcomes})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for mode in ('source', 'select', 'ablation'):
        command = actions.add_parser(mode)
        command.add_argument('--freeze', required=True, type=Path)
        command.add_argument('--output', required=True, type=Path)
        if mode == 'select':
            command.add_argument('--source-dev', required=True, type=Path)
            command.add_argument('--receipts', nargs='+', required=True, type=Path)
        elif mode == 'ablation':
            command.add_argument('--selection', required=True, type=Path)
            command.add_argument('--probe', required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config, frozen, recipe = load_freeze(args.freeze)
    if args.action == 'source':
        source_dev(args, config, frozen, recipe)
    elif args.action == 'select':
        selection(args, config, frozen)
    else:
        ablation(args, config)
