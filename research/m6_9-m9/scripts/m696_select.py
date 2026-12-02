"""Seal a common step and finalist by the new development panels only."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

from scripts.m696_evaluate import evaluate_gates, readout
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m696_protocol import checked_cache, fresh, load_freeze


def source_dev(args, config, frozen, recipe):
    from alice.native.tokenizer import NativeTokenizer

    output = fresh(args.output)
    output.mkdir()
    cache, runtime = checked_cache(config), _runtime()
    _configure_cuda(config['training']['seeds'][0])
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    monitor, started = _monitor(recipe), monotonic()

    def check():
        state = monitor.snapshot()
        if state['memory_limit_exceeded'] or state['telemetry_status'] != 'nvml' or monotonic() - started > 400:
            raise RuntimeError('Source development eval exceeded its resource bounds')

    try:
        _start_monitor(monitor, recipe)
        model, _ = _m69_source('cuda:0')
        result = readout(model, tokenizer, output, config, check, frozen=frozen['suites']['dev'], compact=True)
        write_new(output / 'result.json', result)
    finally:
        write_new(output / 'receipt.json', {'kind': 'alice.m696.source-dev.v1', 'source': config['source'],
            'freeze': ref(args.freeze), 'runtime': runtime, 'cache_before': cache, 'cache_after': checked_cache(config),
            'resources': monitor.stop(), 'wall_s': monotonic() - started})


def matched_schedule(arm_records):
    journals = [checked_ref(run['generator']).read_text().splitlines() for run in arm_records]
    keys = ('step', 'groups', 'grounding_packet_sha256', 'grounding_suite_sha256', 'grounding_targets')
    steps, targets = 0, 0
    for lines in zip(*journals, strict=True):
        a, b, c, d = map(json.loads, lines)
        if any(any(row[key] != a[key] for key in keys) for row in (b, c, d)) or b['natural'] != c['natural']:
            raise ValueError('Grounding or the B/C natural packets differ within a seed')
        steps += 1
        targets += a['grounding_targets']
    if steps != 1024:
        raise ValueError('Verified matrix needs both common checkpoints')
    return {'optimizer_steps': steps, 'grounding_targets': targets, 'groups': 3 * steps,
            'same_grounding_and_masks': True, 'same_B_C_natural_packets': True}


def language_worst(metrics):
    names = ('archived/macro_ce', 'independent/macro_ce', 'archived/narrative_ce', 'independent/narrative_ce')
    return max(0.0, *(metrics['language']['checks'][name]['value'] for name in names))


def select(args, config):
    source = read(checked_ref(ref(args.source_dev)))
    source_meta = read(args.source_dev.with_name('receipt.json'))
    freeze_ref = ref(args.freeze)
    if source_meta['source'] != config['source'] or source_meta['freeze'] != freeze_ref:
        raise ValueError('Expected M6.9 on the same frozen new development panels')
    canary = read(checked_ref(ref(args.canary)))
    if canary['freeze'] != freeze_ref or canary['status'] != 'PASS':
        raise ValueError('The separate canary exposure experiment has not completed')
    planned = config['training']['seeds']
    receipts, runs = {}, {}
    for filename in args.receipts:
        pin = ref(filename)
        row = read(checked_ref(pin))
        if row['status'] != 'PASS' or row['freeze'] != freeze_ref or row['source'] != config['source']:
            raise ValueError('The matrix receipt is incomplete or changed source')
        key = f'{row["arm"]}-{row["seed"]}'
        if key in runs or row['arm'] not in 'ABCD' or row['seed'] not in planned:
            raise ValueError('Unexpected or duplicate matrix receipt')
        runs[key], receipts[key] = row, pin
    seeds = [seed for seed in planned if all(f'{arm}-{seed}' in runs for arm in 'ABCD')]
    if not seeds or seeds != planned[:len(seeds)]:
        raise ValueError('Expected a complete prefix of the seed × arm matrix')
    matched = {str(seed): matched_schedule([runs[f'{arm}-{seed}'] for arm in 'ABCD']) for seed in seeds}
    dev, choice = {}, []
    for arm in 'BCAD':
        for step in config['training']['readouts']:
            keys = [f'{arm}-{seed}' for seed in seeds]
            panels = [read(checked_ref(runs[key]['dev'][str(step)])) for key in keys]
            gates = [evaluate_gates(config, source, panel) for panel in panels]
            dev[f'{arm}-{step}'] = dict(zip(keys, gates, strict=True))
            order = (sum(gate['grounding']['status'] != 'PASS' for gate in gates),
                     sum(gate['language']['status'] != 'PASS' for gate in gates), max(map(language_worst, gates)),
                     sum(gate['memorization']['checks']['operational_inventory_hits']['value'] for gate in gates),
                     sum(gate['generation']['status'] != 'PASS' for gate in gates), step, 'BCAD'.index(arm))
            choice.append((order, arm, step))
    _, finalist, common_step = min(choice)
    early = {}
    initial = runs.get(f'B-{planned[0]}')
    if initial:
        for step, pointer in initial['dev'].items():
            panel = read(checked_ref(pointer))
            gates = evaluate_gates(config, source, panel)
            checks = gates['grounding']['checks']
            rank = (sum(checks[key]['status'] != 'PASS' for key in ('key_swap/both_full', 'key_swap/correct_change')),
                    checks['multi/4_verified/both_full']['status'] != 'PASS', language_worst(gates),
                    gates['memorization']['checks']['operational_inventory_hits']['value'],
                    gates['generation']['status'] != 'PASS', int(step))
            early[step] = {'rank': rank, 'gates': gates, 'readout': pointer}
    endpoints = {}
    for seed in seeds:
        for arm in 'ABCD':
            key = f'{arm}-{seed}'
            endpoint, step = runs[key], str(common_step)
            endpoints[key] = {'arm': arm, 'seed': seed, 'step': common_step,
                              'checkpoint': endpoint['checkpoints'][step], 'inventory': endpoint['inventories'][step],
                              'receipt': receipts[key]}
    write_new(fresh(args.output), {'kind': 'alice.m696.selection.v1', 'status': 'PASS', 'freeze': freeze_ref,
                                  'source': config['source'], 'source_dev': ref(args.source_dev),
                                  'finalist': finalist, 'common_step': common_step, 'seeds': seeds,
                                  'planned_seeds': planned, 'canary': ref(args.canary), 'endpoints': endpoints,
                                  'matrix_status': 'PASS' if seeds == planned else 'BLOCKED_MISSING_SEEDS',
                                  'matched': matched, 'dev_gates': dev, 'rankings': choice,
                                  'early_B': early, 'early_B_choice': min(early, key=lambda step: early[step]['rank']) if early else None})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='action', required=True)
    source = subcommands.add_parser('source')
    decision = subcommands.add_parser('select')
    for cmd in (source, decision):
        for field in ('freeze', 'output'):
            cmd.add_argument(f'--{field}', type=Path, required=True)
    for field in ('canary', 'source_dev'):
        decision.add_argument(f'--{field.replace("_", "-")}', type=Path, required=True)
    decision.add_argument('--receipts', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config, frozen, recipe = load_freeze(args.freeze)
    if args.action == 'source':
        source_dev(args, config, frozen, recipe)
    else:
        select(args, config)
