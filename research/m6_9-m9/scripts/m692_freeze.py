"""Freeze the disjoint M6.9.2 experiment after the input-delivery diagnostic gate."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.m68_evaluation import ref, write_new
from training.m691_protocol import cache_manifest, checked_ref, fla_origin, read
from training.m692_protocol import CONFIG, FREEZE_KIND, ROOT, fresh_path, source_refs


def main():
    from alice.native.tokenizer import NativeTokenizer
    from training.m692_data import audit_splits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    path = fresh_path(args.output)
    config = read(CONFIG)
    sources = source_refs(config)
    diagnosis = read(args.diagnosis)
    if (diagnosis['status'] != 'PASS' or diagnosis['historical_m652_gate'] != 'FAIL'
            or diagnosis['checkpoint_refs']['m69'] != sources['m69']
            or diagnosis['checkpoint_refs']['control_a'] != sources['old_A']
            or diagnosis['checkpoint_refs']['balanced_b'] != sources['old_B']):
        raise ValueError('The input, scoring, and gradient diagnosis has not passed for all controls')
    fla = fla_origin()
    runtime = config['runtime']
    if fla['commit'] != runtime['fla_commit']:
        raise ValueError('Installed FLA differs from the experimental contract')
    audit = audit_splits(NativeTokenizer(checked_ref(sources['tokenizer'])))
    splits = audit['splits']
    if any(splits[name]['groups'] != config['evaluation'][f'{name}_groups'] for name in ('dev', 'holdout')):
        raise ValueError('The data do not fit the registered group counts')
    code = (
        'training/m692_protocol.py', 'training/m692_data.py', 'training/m692_training.py',
        'scripts/m692_evaluate.py', 'scripts/m692_decisions.py',
        'scripts/m691_evaluate.py', 'training/m691_metrics.py', 'training/m691_data.py',
        'training/m69_grounding.py', 'training/m69_training.py', 'training/m68_evaluation.py',
        'training/m68_inference.py', 'training/m68_data.py', 'alice/native/model.py',
        'alice/native/config.py', 'alice/native/tokenizer.py', 'configs/m6_4/eval_plan_v2.json',
    )
    write_new(path, {'kind': FREEZE_KIND, 'config': ref(CONFIG), 'sources': sources, 'fla': fla,
                     'training_sha256': splits['train']['sha256'], 'dev_sha256': splits['dev']['sha256'],
                     'holdout_sha256': splits['holdout']['sha256'], 'data_audit': audit,
                     'training_autotune': cache_manifest(ROOT / runtime['train_cache_archive']),
                     'eval_autotune': cache_manifest(ROOT / runtime['eval_cache_archive']),
                     'historical_m652_gate': 'FAIL', 'diagnosis': ref(args.diagnosis),
                     'code': {name: ref(ROOT / name) for name in code}, 'created_unix': time.time(),
                     'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()})
    print(f'Frozen 64 groups, holdout SHA256 {splits["holdout"]["sha256"]}')


if __name__ == '__main__':
    main()
