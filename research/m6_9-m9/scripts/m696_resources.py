"""Report observed compute, token budgets and verified checkpoint references."""

import argparse
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m696_protocol import fresh, load_freeze


def main(args):
    config, _, _ = load_freeze(args.freeze)
    freeze = ref(args.freeze)
    selected, held, canary = (read(checked_ref(ref(path))) for path in (args.selection, args.holdout, args.canary))
    if any(report['freeze'] != freeze or report['status'] != 'PASS' for report in (selected, held, canary)):
        raise ValueError('Expected completed receipts under the same immutable freeze')
    refs, matrix = {'source': config['source']}, {}
    for name, endpoint in selected['endpoints'].items():
        run = read(checked_ref(endpoint['receipt']))
        if run['status'] != 'PASS' or run['freeze'] != freeze:
            raise ValueError(f'Incomplete {name}')
        history = None
        if run['historical_reuse']:
            raw = read(checked_ref(run['historical_reuse']))
            history = {key: raw.get(key) for key in ('cuda_seconds', 'training_GPU_energy_Wh', 'wall_s', 'resources')}
            history['counts_reused_here'] = run['resume_step']
            history['receipt'] = run['historical_reuse']
        for step, pin in run['checkpoints'].items():
            checked_ref(pin)
            refs[f'{name}/{step}'] = pin
        matrix[name] = {**{key: run[key] for key in ('steps_optimized_here', 'resume_step',
            'shared_prefix_steps_verified', 'token_counts', 'cuda_seconds_here', 'training_energy_here_Wh',
            'optimizer_wall_s_here', 'wall_s', 'resources')}, 'receipt': endpoint['receipt'], 'history': history}
    for name, subject in canary['subjects'].items():
        if 'checkpoint' in subject:
            refs[f'canary/{name}'] = subject['checkpoint']
            checked_ref(refs[f'canary/{name}'])
    write_new(fresh(args.output), {'kind': 'alice.m696.resources-and-checkpoints.v1', 'freeze': freeze,
        'selected_common_step': selected['common_step'], 'matrix': matrix, 'checkpoint_sha256': refs,
        'actual_new_optimizer_steps': sum(row['steps_optimized_here'] for row in matrix.values()),
        'actual_new_optimizer_wall_s': sum(row['optimizer_wall_s_here'] for row in matrix.values()),
        'actual_new_training_energy_Wh': sum(row['training_energy_here_Wh'] for row in matrix.values()),
        'canary': {'receipt': ref(args.canary), 'resources': canary['resources'], 'wall_s': canary['wall_s']},
        'holdout': {'receipt': ref(args.holdout), 'resources': held['resources'], 'wall_s': held['wall_s']},
        'scope': 'Historical measured compute stays attached to the original raw receipts and is not counted as newly spent. '
                 'D uses a single joint forward, so the replay portion cannot be timed separately without changing its recipe.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'selection', 'holdout', 'canary', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    main(parser.parse_args())
