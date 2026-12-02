"""Local, immutable inputs for the M6.9.3 diagnostic runs."""

import os
from pathlib import Path

from training.m68_evaluation import ROOT, ref
from training.m691_protocol import cache_manifest, checked_ref, fla_origin, read

CONFIG = ROOT / 'configs/m6_9_3/experiment_v1.json'
EXPERIMENTS = ROOT / 'experiments/m6_9_3'


def load_config():
    config = read(CONFIG)
    if (config['historical_m652_gate'] != 'FAIL'
            or fla_origin()['commit'] != config['runtime']['fla_commit']):
        raise ValueError('The frozen historical FAIL or installed FLA differs')
    for label in ('source', 'tokenizer'):
        checked_ref(config[label])
    return config


def fresh_directory(path):
    path = Path(path).absolute()
    if path.resolve() != path or path == EXPERIMENTS or not path.is_relative_to(EXPERIMENTS) or path.exists():
        raise ValueError('Use a new directory under experiments/m6_9_3')
    return path


def check_archived_cache(config):
    directory = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    if directory.resolve() != directory or not directory.is_relative_to(ROOT / '.scratch'):
        raise ValueError('Use a dedicated working copy of the archived Triton cache')
    selected = cache_manifest(directory)
    archive = cache_manifest(ROOT / config['runtime']['train_cache_archive'])
    if not archive['count'] or any(selected['records'].get(key) != value for key, value in archive['records'].items()):
        raise ValueError('Archived Triton autotune choices differ')
    return {'directory': str(directory), **selected}


def load_freeze(path):
    config = load_config()
    freeze = read(path)
    if freeze['kind'] != 'alice.m693.data-freeze.v1' or freeze['config'] != ref(CONFIG):
        raise ValueError('M6.9.3 data or protocol is not frozen')
    for item in freeze['code'].values():
        checked_ref(item)
    return config, freeze
