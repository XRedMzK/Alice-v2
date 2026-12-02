"""Seal the M6.9.1 sources, metric contract and data identities before training."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.m68_evaluation import ref, write_new
from training.m691_protocol import CONFIG, FREEZE_KIND, ROOT, cache_manifest, checked_ref, fla_origin, fresh_path, read


def main():
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_data import audit_splits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    path = fresh_path(args.output)
    cfg = read(CONFIG)
    source_paths = {name: checked_ref(pin) for name, pin in cfg['sources'].items()}
    runtime = cfg['runtime']
    fla = fla_origin()
    if fla['commit'] != runtime['fla_commit']:
        raise ValueError('Installed FLA differs from the frozen configuration')
    audit = audit_splits(NativeTokenizer(source_paths['tokenizer']), cfg['training']['updates'])
    splits = audit['splits']
    if any(splits[split]['groups'] != cfg['evaluation'][f'{split}_groups'] for split in ('dev', 'holdout')):
        raise ValueError('Evaluation split group counts differ from the registered plan')
    code = (
        'training/m691_protocol.py', 'training/m691_data.py', 'training/m691_metrics.py',
        'training/m691_training.py', 'scripts/m691_compare.py', 'scripts/m691_evaluate.py',
        'training/m69_grounding.py', 'training/m69_training.py', 'training/m68_inference.py',
        'training/m68_evaluation.py', 'training/m68_data.py', 'scripts/m69_kda_qualify.py',
        'alice/native/model.py', 'alice/native/config.py', 'alice/native/tokenizer.py',
        'configs/m6_4/eval_plan_v2.json',
    )
    result = {'kind': FREEZE_KIND, 'historical_m652_gate': 'FAIL', 'created_unix': time.time(),
              'config': ref(CONFIG), 'sources': cfg['sources'], 'fla': fla,
              'old_report': ref(ROOT / 'docs/M6_9_INPUT_GROUNDING_REPORT.md'),
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'code': {name: ref(ROOT / name) for name in code}, 'data_audit': audit,
              'dev_sha256': splits['dev']['sha256'], 'holdout_sha256': splits['holdout']['sha256'],
              'training_sha256': {name: splits[name]['sha256'] for name in ('A', 'B')},
              'archived_autotune': cache_manifest(ROOT / runtime['eval_cache_archive']),
              'training_autotune': cache_manifest(ROOT / runtime['train_cache_archive'])}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new(path, result)
    print(f'Frozen {splits["holdout"]["groups"]} holdout groups, SHA256 {result["holdout_sha256"]}', flush=True)


if __name__ == '__main__':
    main()
