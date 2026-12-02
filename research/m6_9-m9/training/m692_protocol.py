"""M6.9.2 contract and immutable run inputs."""

from pathlib import Path

from training.m68_evaluation import ROOT, ref
from training.m691_protocol import checked_ref, fla_origin, read

EXPERIMENTS = ROOT / 'experiments/m6_9_2'
CONFIG = ROOT / 'configs/m6_9_2/experiment_v1.json'
FREEZE_KIND = 'alice.m692.freeze.v1'


def fresh_path(path):
    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS) or path.exists():
        raise ValueError('Use a new path inside experiments/m6_9_2')
    return path


def source_refs(config):
    refs = {}
    for name, pin in config['sources'].items():
        path = ROOT / pin['path']
        if path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError(f'Invalid source path: {name}')
        actual = ref(path)
        if any(actual[key] != value for key, value in pin.items()):
            raise ValueError(f'Frozen control has changed: {name}')
        refs[name] = actual
    return refs


def load_freeze(path):
    frozen = read(path)
    if frozen['kind'] != FREEZE_KIND or frozen['historical_m652_gate'] != 'FAIL':
        raise ValueError('Expected the M6.9.2 freeze with historical mixed-dispatch FAIL')
    if checked_ref(frozen['config']) != CONFIG:
        raise ValueError('Unexpected frozen protocol')
    config = read(CONFIG)
    if frozen['sources'] != source_refs(config) or fla_origin()['commit'] != config['runtime']['fla_commit']:
        raise ValueError('Frozen sources or installed FLA differ')
    for entry in frozen['code'].values():
        checked_ref(entry)
    return frozen
