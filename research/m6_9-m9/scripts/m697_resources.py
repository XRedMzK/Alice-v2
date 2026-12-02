"""Verify the checkpoint registry and summarize observed M6.9.7 resources."""

import argparse
from collections import Counter
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m697_protocol import LEGACY, fresh, load_freeze


def _timing(run):
    return {key: run[key] for key in ('updates', 'token_counts', 'cuda_seconds', 'optimizer_wall_s',
            'training_energy_wh', 'wall_s', 'resources', 'runtime', 'cache_before', 'cache_after')}


def _baseline_comparison(checkpoints, seeds):
    historical = ref(LEGACY/'holdout-v1/result.json')
    old = read(checked_ref(historical))['subjects']
    observations = {}
    for seed in seeds:
        for arm, archived_arm in (('A', 'D'), ('C', 'C')):
            name, archived_name = f'{arm}-{seed}', f'{archived_arm}-{seed}'
            names = (checkpoints[name], old[archived_name]['checkpoint'])
            pair = [read(checked_ref(pointer).with_suffix('.json'))['model_tensor_sha256'] for pointer in names]
            observations[name] = {'archived_name': archived_name, 'archived_checkpoint': names[1],
                                  'trial_model_tensor_sha256': pair[0], 'archived_model_tensor_sha256': pair[1],
                                  'exact_tensor_match': pair[0] == pair[1]}
    return {'receipt': historical, 'subjects': observations}


def main(args):
    config, _, _ = load_freeze(args.freeze)
    seal = ref(args.freeze)
    selected, held = (read(checked_ref(ref(path))) for path in (args.selection, args.holdout))
    if any(result['status'] != 'PASS' or result['freeze'] != seal for result in (selected, held)):
        raise ValueError('Expected verified training and holdout from the same frozen protocol')
    matrix, summary = {}, {}
    checkpoints = {'source': config['source']}
    for arm in 'ABCD':
        cuda_seconds, runs = Counter(), []
        for seed in selected['seeds']:
            name = f'{arm}-{seed}'
            endpoint = selected['endpoints'][name]
            run = read(checked_ref(endpoint['receipt']))
            if (run['status'] != 'PASS' or run['updates'] != config['training']['updates']
                    or endpoint['checkpoint'] != run['checkpoints'][str(run['updates'])]):
                raise ValueError(f'Missing optimizer updates or checkpoint in {name}')
            checked_ref(endpoint['checkpoint'])
            checkpoints[name] = endpoint['checkpoint']
            matrix[name] = {'receipt': endpoint['receipt'], **_timing(run)}
            runs.append(run)
            cuda_seconds.update(run['cuda_seconds'])
        summary[arm] = {'updates': sum(run['updates'] for run in runs), 'cuda_seconds': dict(cuda_seconds),
                        'optimizer_wall_s': sum(run['optimizer_wall_s'] for run in runs),
                        'training_energy_wh': sum(run['training_energy_wh'] for run in runs),
                        'lifecycle_wall_s': sum(run['wall_s'] for run in runs),
                        'lifecycle_energy_wh': sum(run['resources']['gpu_energy_wh'] for run in runs),
                        'max_peak_cuda_allocated_bytes': max(run['resources']['cuda_peak_allocated_bytes'] for run in runs),
                        'max_peak_nvml_used_bytes': max(run['resources']['gpu_peak_memory_used_bytes'] for run in runs)}
    write_new(fresh(args.output), {'kind': 'alice.m697.resources.v1', 'status': 'PASS', 'freeze': seal,
        'selection': ref(args.selection), 'holdout': {'receipt': ref(args.holdout), 'telemetry': held['resources'],
                                                      'wall_s': held['wall_s']},
        'matrix': matrix, 'by_arm': summary, 'checkpoints': checkpoints,
        'reproduced_original_stream_controls': _baseline_comparison(checkpoints, selected['seeds']), 'new_main_updates': sum(
            row['updates'] for row in summary.values()), 'definition': 'CUDA event timings, NVML energy and peak memory. '
            'Training energy spans optimizer segments. Lifecycle energy includes loading, generation and validation.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'selection', 'holdout', 'output'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    main(parser.parse_args())
