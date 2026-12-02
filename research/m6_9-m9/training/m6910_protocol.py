"""Seal source checkpoints and independent raw-text cohorts before head training."""

import argparse
from dataclasses import asdict
from pathlib import Path
import re
from time import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read


EXPERIMENTS = ROOT/'experiments/m6_9_10'
CONFIG = ROOT/'configs/m6_9_10/experiment_v1.json'
KIND = 'alice.m6910.freeze.v1'


def fresh(path):
    target = Path(path).absolute()
    if target.resolve() != target or not target.is_relative_to(EXPERIMENTS) or target == EXPERIMENTS or target.exists():
        raise ValueError('Choose a fresh local M6.9.10 output path')
    return target


def archives(config):
    path9, path8 = (ref(ROOT/config[name]) for name in ('historical_m699', 'historical_m698'))
    result9, result8 = (read(checked_ref(pin)) for pin in (path9, path8))
    h9 = result9['criteria']
    if (any(h9[key] != expected for key, expected in (
            ('execution', 'PASS'), ('research_mechanism', 'PASS'), ('research_D2_intervention', 'FAIL'),
            ('promotion', 'FAIL'), ('grounding', 'FAIL'), ('language', 'PASS'), ('generation', 'PASS')))
            or result8['criteria']['promotion'] != 'FAIL' or result9['held']['status'] != 'CLOSED_DEV_GATE'
            or result8['held']['status'] != 'CLOSED_DEV_GATE'
            or h9['noninferiority'] != 'NOT_EVALUATED' or result9['historical_m652_gate'] != 'FAIL'
            or result8['checkpoints']['source'] != config['source'] or result9['checkpoints']['source'] != config['source']):
        raise ValueError('Required frozen historical claims or source identity differ')
    checkpoints = {'A0': config['source']}
    for arm in ('D0', 'D1'):
        for seed in config['training']['seeds']:
            name = f'{arm}-{seed}'
            old = result9['checkpoints'][name]
            if old['verification']['status'] != 'PASS' or old['endpoint'] != result8['checkpoints'][name]:
                raise ValueError(f'Archive provenance differs for {name}')
            checkpoints[name] = old['endpoint']
    for checkpoint in checkpoints.values():
        checked_ref(checkpoint)
    selection8 = read(checked_ref(result8['selection']))
    if not selection8['holdout_status'].startswith('CLOSED'):
        raise ValueError('Expected an unopened historical held panel')
    return checkpoints, (path9, path8, result8['selection'], result8['freeze'])


def load_freeze(path):
    config, frozen = read(CONFIG), read(path)
    if (config['kind'] != 'alice.m6910.frozen-core-contextual-copy.v1' or frozen['kind'] != KIND
            or frozen['status'] != 'PASS' or frozen['config'] != ref(CONFIG)):
        raise ValueError('The M6.9.10 freeze or config differs')
    for pin in (*frozen['code'].values(), *frozen['inputs']):
        checked_ref(pin)
    return config, frozen


def read_split(frozen, split, *, selection=None):
    if split in ('final', 'stress') and (
            not selection or selection.get('kind') != 'alice.m6910.dev-lock.v1'
            or selection.get('locked_before_final') is not True or selection.get('status') != 'PASS'):
        raise ValueError('The independent final and stress panels require the sealed dev selection')
    return read(checked_ref(frozen['panels'][split]['input']))


def freeze_protocol(args):
    from alice.native.tokenizer import NativeTokenizer
    from training.m6910_panels import audit_panels, make_panels

    config = read(CONFIG)
    checkpoints, history = archives(config)
    mechanism, cuda = ref(args.mechanism), ref(args.cuda_test)
    if read(checked_ref(mechanism))['status'] != 'PASS' or not re.search(r'\b1 passed\b', checked_ref(cuda).read_text()):
        raise ValueError('The pre-head mechanistic and CUDA controls must finish before freeze')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    bundle, output = fresh(args.bundle), fresh(args.output)
    bundle.mkdir()
    settings = config['data']
    sizes = {name: settings[f'{name}_groups'] for name in ('train', 'overfit', 'dev', 'final', 'stress')}
    panels = make_panels(tokenizer, seed=settings['seed'], sizes=sizes)
    audit = audit_panels(panels, tokenizer, seed=settings['seed'])
    for cases in panels.values():
        for case in cases:
            if case.status != 'value' and set(case.alternatives) != set(config['outputs'][case.language][case.status]):
                raise ValueError('Case and protocol refusal surfaces differ')
    if len(panels['train']) < config['training']['updates'] * config['training']['batch_size']:
        raise ValueError('Independent fresh-stream rows cannot meet the preregistered budget')
    pointers = {}
    for split, items in panels.items():
        destination = bundle/f'{split}.json'
        records = [asdict(case) for case in items]
        write_new(destination, records)
        pointers[split] = {'input': ref(destination), 'cases': len(records),
                           'groups': len({row['group_id'] for row in records})}
    preflights = [ref(EXPERIMENTS/name) for name in ('candidate-preflight-v1.json', 'panel-candidate-preflight-v1.json')]
    protected = ('training/m6910_copy.py', 'training/m6910_panels.py', 'training/m6910_protocol.py',
                 'training/m6910_train.py', 'scripts/m6910_evaluate.py', 'scripts/m6910_run.py',
                 'scripts/m6910_mechanism.py', 'alice/native/model.py', 'alice/native/config.py')
    write_new(output, {'kind': KIND, 'status': 'PASS', 'config': ref(CONFIG), 'created_unix': time(),
        'checkpoints': checkpoints, 'panels': pointers, 'panel_audit': audit, 'mechanism': mechanism,
        'cuda_regression': cuda, 'inputs': [config['tokenizer'], *history, mechanism, cuda, *preflights],
        'code': {name: ref(ROOT/name) for name in protected}, 'historical_holdouts': 'CLOSED', 'historical_m652_gate': 'FAIL'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('mechanism', 'cuda-test', 'output', 'bundle'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    freeze_protocol(parser.parse_args())
