"""Read the original Fresh Stream trajectory on new dev before new fitting."""

import argparse
import os
from pathlib import Path
from time import monotonic

from scripts.m695_evaluate import readout
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
from training.m694_training import Inventory, load_candidate as load_historical
from training.m695_checkpoint import load_candidate
from training.m695_protocol import checked_cache, fresh_path, load_freeze
from training.m69_training import load_pilot


def historical_points(frozen):
    root = ROOT / 'experiments/m6_9_4'
    lock = read(root / 'endpoint-lock-v1.json')
    b = read(checked_ref(lock['receipts']['B']))
    pilot = read(checked_ref(b['prior']))
    reconstruction = read(root.parent / 'm6_9_5/reconstruct-v1/result.json')
    if (reconstruction['status'] != 'PASS' or not reconstruction.get('reproduced_archived_endpoint')
            or reconstruction['start'] != pilot['endpoint'] or reconstruction['archived_endpoint'] != b['endpoint']
            or reconstruction['archived_endpoint'] != frozen):
        raise ValueError('This timeline requires an exactly reproduced historical Fresh Stream endpoint')
    return {256: (pilot['endpoint'], load_historical), 512: (reconstruction['snapshots']['512'], load_candidate),
            768: (reconstruction['snapshots']['768'], load_candidate), 1024: (b['endpoint'], load_historical)}, lock


def inventory_points(tokenizer, steps, config):
    from training.m694_data import TrainingStream

    cfg = config['training']
    stream = TrainingStream(tokenizer, seed=cfg['seed'], evaluation_seed=cfg['stream_evaluation_seed'])
    inventory, result = Inventory(), {}
    for step in range(1, max(steps) + 1):
        _, cases = stream.packet(step - 1)
        inventory.update(cases, {'groups': {case.group_id for case in cases}})
        if step in steps:
            result[step] = inventory.as_dict()
    return result


def evaluate(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer

    config, frozen = load_freeze(args.freeze)
    cfg = config['training']
    points, lock = historical_points(config['historical_B'])
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    inventories = inventory_points(tokenizer, points, config)
    cache = checked_cache(config)
    runtime = _runtime()
    _configure_cuda(cfg['seed'])
    destination = fresh_path(args.output)
    destination.mkdir()
    monitor, start = _monitor(cfg), monotonic()
    result = {'kind': 'alice.m695.history-dev-timeline.v1', 'status': 'FAIL', 'freeze': ref(args.freeze),
              'cache_before': cache, 'runtime': runtime, 'subjects': {}, 'M694_archive_audit': {}}

    def check():
        s = monitor.snapshot()
        if s['memory_limit_exceeded'] or s['telemetry_status'] != 'nvml' or monotonic() - start > 1200:
            raise RuntimeError('Historical dev timeline exceeded its resource bound')

    try:
        _start_monitor(monitor, cfg)
        for name, (pin, loader, inventory) in {'source': (config['source'], load_pilot, None), **{
                str(step): (pin, loader, inventories[step]) for step, (pin, loader) in points.items()}}.items():
            model, _ = loader(checked_ref(pin), 'cuda:0')
            folder = destination / name
            panel = readout(model, tokenizer, folder, config, check, train_inventory=inventory,
                            frozen=frozen['suites']['dev'])
            output = folder / 'result.json'
            write_new(output, panel)
            inventory_pin = None
            if inventory is not None:
                path = folder / 'inventory.json'
                write_new(path, inventory)
                inventory_pin = ref(path)
            result['subjects'][name] = {'checkpoint': pin, 'readout': ref(output), 'inventory': inventory_pin,
                                        'grounding': {key: panel['grounding']['rates'][key]['count'] for key in (
                                            'key_swap/both_full', 'key_swap/correct_change', 'key_swap/wrong_neighbor',
                                            'category/absent/absence', 'multi/3_verified/both_full', 'multi/4_verified/both_full')},
                                        'macro_ce': panel['language']['macro_ce'],
                                        'narrative_ce': panel['language']['narrative_ce']}
            print(name, result['subjects'][name]['grounding'], panel['language']['macro_ce'], flush=True)
            del model
            torch.cuda.empty_cache()
        archive = {}
        for name, pin in lock['receipts'].items():
            r = read(checked_ref(pin))
            p = read(checked_ref(r['prior'])) if r['prior'] else None
            readings = [*(p['eval'] if p else ()), *r['eval']]
            archive[name] = {'receipt': pin, 'metrics': r['optimizer_log'],
                             'pilot_metrics': p['optimizer_log'] if p else None, 'readouts': []}
            for entry in readings:
                raw = read(checked_ref(entry['result']))
                lang = raw.get('language')
                archive[name]['readouts'].append({'step': entry['step'], 'both_full': entry['key_swap/both_full'],
                                                 'macro_ce': lang['macro_ce'] if lang else None,
                                                 'narrative_ce': lang['narrative_ce'] if lang else None})
        result.update(status='PASS', M694_archive_audit=archive)
    finally:
        result.update(cache_after=checked_cache(config), resources=monitor.stop(), wall_s=monotonic() - start)
        write_new(destination / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('freeze', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    evaluate(parser.parse_args())
