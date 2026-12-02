"""Frozen local inputs and Triton cache identity for M6.9.1."""

from importlib import metadata
import hashlib
import json
from pathlib import Path

from training.m68_evaluation import ROOT, ref, sha

EXPERIMENTS = ROOT / 'experiments/m6_9_1'
CONFIG = ROOT / 'configs/m6_9_1/experiment_v1.json'
FREEZE_KIND = 'alice.m691.experiment-freeze.v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked_ref(reference):
    path = ROOT / reference['path']
    if path.resolve() != path or not path.is_relative_to(ROOT) or ref(path) != reference:
        raise ValueError(f'Frozen artifact differs: {path}')
    return path


def fresh_path(path):
    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS) or path.exists():
        raise ValueError('Use a new path inside experiments/m6_9_1')
    return path


def cache_manifest(directory):
    directory = Path(directory).absolute()
    records = {}
    for path in sorted(directory.rglob('*.autotune.json')):
        data = read(path)
        name = str(path.relative_to(directory))
        best = min(data['configs_timings'], key=lambda row: row[1])[0]
        records[name] = {'winner': best, 'key': data['key'], 'file_sha256': sha(path)}
    return {'count': len(records), 'sha256': digest(records), 'records': records}


def fla_origin():
    dist = metadata.distribution('flash-linear-attention')
    vcs = json.loads(dist.read_text('direct_url.json'))['vcs_info']
    return {'version': dist.version, 'commit': vcs['commit_id']}


def load_freeze(path):
    freeze = read(path)
    if freeze['kind'] != FREEZE_KIND or freeze['historical_m652_gate'] != 'FAIL':
        raise ValueError('Expected the M6.9.1 frozen protocol and historical FAIL state')
    if checked_ref(freeze['config']) != CONFIG:
        raise ValueError('Unexpected experiment protocol')
    config = read(CONFIG)
    if freeze['sources'] != config['sources'] or fla_origin()['commit'] != config['runtime']['fla_commit']:
        raise ValueError('Frozen sources or FLA version differ')
    for entry in freeze['sources'].values():
        checked_ref(entry)
    for entry in freeze['code'].values():
        checked_ref(entry)
    return freeze
