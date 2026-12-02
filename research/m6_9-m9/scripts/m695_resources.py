"""Collect exact supervised-token counts and measured compute across M6.9.5."""

import argparse
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m695_protocol import EXPERIMENTS, fresh_path, load_freeze


def describe(pin, freeze):
    report = read(checked_ref(pin))
    if report['freeze'] != freeze or report['status'] != 'PASS':
        raise ValueError('Resource receipts must be complete and bound to the same freeze')
    parent = read(checked_ref(report['prior'])) if report.get('prior') else None
    stages = (report, parent) if parent else (report,)
    peaks = {key: max(stage['resources'][key] for stage in stages)
             for key in ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes', 'gpu_peak_memory_used_bytes')}
    result = {'receipt': pin, 'wall_s': sum(stage['wall_s'] for stage in stages),
              'NVML_GPU_Wh_all_stages': sum(stage['resources']['gpu_energy_wh'] for stage in stages), **peaks}
    for field in ('phase', 'steps', 'seed', 'tokens', 'cuda_seconds', 'training_GPU_energy_Wh', 'kl_weight'):
        if field in report:
            result[field] = report[field]
    return result


def main(args):
    config, _ = load_freeze(args.freeze)
    freeze = ref(args.freeze)
    arms = {name: describe(ref(getattr(args, name.lower())), freeze) for name in ('A', 'B', 'C')}
    if len({row['tokens']['grounding'] for row in arms.values()}) != 1 or len({row['steps'] for row in arms.values()}) != 1:
        raise ValueError('Matched arms disagree in grounding token or optimizer-step count')
    calibration = read(checked_ref(ref(args.kl_selection)))
    if calibration['freeze'] != freeze or calibration['status'] != 'PASS':
        raise ValueError('Missing completed KL calibration')
    extra = [describe(row['receipt'], freeze) for row in calibration['trials'] if row['receipt'] != calibration['winning_trial']]
    checkpoints = {'source': config['source'], 'historical_B': config['historical_B']}
    for path in sorted(EXPERIMENTS.rglob('*.pt')):
        pin = read(path.with_suffix('.json'))['checkpoint']
        if checked_ref(pin) != path:
            raise ValueError(f'Unexpected checkpoint receipt for {path}')
        checkpoints[str(path.relative_to(EXPERIMENTS))] = pin
    write_new(fresh_path(args.output), {'kind': 'alice.m695.tokens-and-gpu.v1', 'freeze': freeze, 'arms': arms,
                                       'unused_KL_calibration': extra, 'repeat': describe(ref(args.repeat), freeze),
                                       'holdout': describe(ref(args.holdout), freeze), 'drift': describe(ref(args.drift), freeze),
                                       'checkpoints': checkpoints,
                                       'energy_definition': 'Physical GPU NVML integral. Per-training interval excludes dev inference and storage. '
                                                            'CUDA segments include asynchronous kernels and synchronization between instrumentation events.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'a', 'b', 'c', 'kl_selection', 'repeat', 'holdout', 'drift', 'output'):
        parser.add_argument(f'--{field.replace("_", "-")}', type=Path, required=True)
    main(parser.parse_args())
