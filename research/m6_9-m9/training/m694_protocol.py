"""Frozen data and numerical protocol for M6.9.4."""

import hashlib
import json
import os
from pathlib import Path
import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import cache_manifest, checked_ref, fla_origin, read
from training.m69_grounding import suite_sha256

CONFIG = ROOT / 'configs/m6_9_4/experiment_v1.json'
EXPERIMENTS = ROOT / 'experiments/m6_9_4'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fresh_directory(path):
    path = Path(path).absolute()
    if path.resolve() != path or path == EXPERIMENTS or not path.is_relative_to(EXPERIMENTS) or path.exists():
        raise ValueError('Choose a fresh local path under experiments/m6_9_4')
    return path


def load_config():
    config = read(CONFIG)
    if (config['historical_m652_gate'] != 'FAIL'
            or fla_origin()['commit'] != config['runtime']['fla_commit']):
        raise ValueError('Historical FAIL or FLA source differs')
    for key in ('source', 'tokenizer'):
        checked_ref(config[key])
    return config


def checked_cache(config):
    path = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    if path.resolve() != path or not path.is_relative_to(ROOT / '.scratch'):
        raise ValueError('Use a dedicated working copy in .scratch')
    archive = cache_manifest(ROOT / config['runtime']['train_cache_archive'])
    working = cache_manifest(path)
    if archive != working or archive['sha256'] != config['runtime']['cache_manifest_sha256']:
        raise ValueError('The imported 34 autotune records differ from the qualified archive')
    return {'path': str(path.relative_to(ROOT)), **working}


def checked_cases(split, config, freeze, tokenizer):
    from training.m694_data import build_cases, build_extra_cases, evaluation_metadata

    seed = config['evaluation']['seed']
    cases = build_cases(split, tokenizer, seed=seed)
    metadata = evaluation_metadata(split, tokenizer, seed=seed)
    extras = build_extra_cases(split, tokenizer, seed=seed)
    info = {'sha256': suite_sha256(cases), 'metadata_sha256': digest(metadata), 'extra_sha256': suite_sha256(extras),
            'groups': len({case.group_id for case in cases}), 'rows': len(cases)}
    if info['groups'] != config['evaluation'][f'{split}_groups'] or set(metadata) != {case.group_id for case in cases}:
        raise ValueError(f'Invalid group composition in {split}')
    if freeze is not None and freeze['suites'][split] != info:
        raise ValueError(f'The {split} split no longer matches its frozen identity')
    return cases, metadata, info


def freeze_protocol(path):
    from alice.native.tokenizer import NativeTokenizer
    from training.m694_data import audit_splits
    from training.m69_training import ASSISTANT_REPLAY, CLM_REPLAY

    config = load_config()
    path = fresh_directory(path)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    suites = {split: checked_cases(split, config, None, tokenizer)[2] for split in ('dev', 'holdout')}
    training_audit = audit_splits(tokenizer, seed=config['training']['seed'],
                                 evaluation_seed=config['evaluation']['seed'], steps=config['training']['pilot_updates'])
    code = ('training/m694_data.py', 'training/m694_protocol.py', 'training/m694_training.py',
            'scripts/m694_evaluate.py', 'scripts/m694_select.py', 'training/m691_metrics.py', 'scripts/m692_evaluate.py',
            'training/m69_training.py', 'alice/native/model.py', 'alice/native/config.py')
    value = {'kind': 'alice.m694.frozen-protocol.v1', 'config': ref(CONFIG), 'suites': suites,
             'code': {name: ref(ROOT / name) for name in code}, 'training_audit': training_audit,
             'replay': [ref(CLM_REPLAY), ref(ASSISTANT_REPLAY)],
             'created_unix': time.time(), 'historical_m652_gate': 'FAIL'}
    write_new(path, value)
    return value


def load_freeze(path):
    config = load_config()
    freeze = read(path)
    if (freeze['kind'] != 'alice.m694.frozen-protocol.v1' or freeze['config'] != ref(CONFIG)
            or freeze['historical_m652_gate'] != 'FAIL'):
        raise ValueError('Expected a frozen M6.9.4 protocol')
    for pin in [*freeze['code'].values(), *freeze['replay']]:
        checked_ref(pin)
    return config, freeze


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_protocol(args.freeze)['suites']))
