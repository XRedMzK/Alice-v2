"""Immutable data, selection thresholds, checkpoints and cached runtime for M6.9.5."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, digest, fla_origin, read
from training.m694_protocol import checked_cache
from training.m695_checkpoint import EXPERIMENTS

CONFIG = ROOT / 'configs/m6_9_5/experiment_v1.json'


def fresh_path(path):
    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS) or path == EXPERIMENTS or path.exists():
        raise ValueError('Choose a fresh local M6.9.5 output')
    return path


def config_from_disk():
    config = read(CONFIG)
    if (config['historical_m652_gate'] != 'FAIL'
            or fla_origin()['commit'] != config['runtime']['fla_commit']):
        raise ValueError('Historical FAIL state or qualified installed FLA changed')
    for label in ('source', 'tokenizer', 'historical_B'):
        checked_ref(config[label])
    return config


def load_freeze(path):
    config = config_from_disk()
    data = read(path)
    if data['kind'] != 'alice.m695.frozen-protocol.v1' or data['config'] != ref(CONFIG) or data['historical_m652_gate'] != 'FAIL':
        raise ValueError('Expected the immutable M6.9.5 protocol')
    for pin in [*data['code'].values(), *data['sources'].values()]:
        checked_ref(pin)
    return config, data


def freeze_protocol(path):
    from alice.native.tokenizer import NativeTokenizer
    from training.m695_grounding import audit, evaluation_metadata
    from training.m695_language import build_dialogue_cases, build_language_cases, build_replay_plan, language_freeze, replay_source_refs

    config = config_from_disk()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    ground = audit(tokenizer)
    language = language_freeze(tokenizer)
    suites = {}
    for split, lang_split in (('dev', 'dev'), ('holdout', 'test')):
        lang = build_language_cases(tokenizer, lang_split)
        dialogues = build_dialogue_cases(lang_split)
        suites[split] = {**ground[split], 'metadata_sha256': digest(evaluation_metadata(split, tokenizer)),
                         'language_sha256': digest([asdict(row) for row in lang]),
                         'dialogue_sha256': digest([asdict(row) for row in dialogues]),
                         'language_docs': len(lang), 'dialogue_cases': len(dialogues)}
        if suites[split]['groups'] != config['evaluation'][f'{split}_groups']:
            raise ValueError('Grounding group count differs from the prescribed suite')
    train = config['training']
    replay = {str(seed): build_replay_plan(config['tokenizer'], seed, train['updates']).audit
              for seed in (train['seed'], train['repeat_seed'])}
    code = ('training/m695_protocol.py', 'training/m695_checkpoint.py', 'training/m695_training.py',
            'training/m695_language.py', 'training/m695_grounding.py', 'training/m694_data.py',
            'scripts/m695_evaluate.py', 'scripts/m695_select.py', 'scripts/m695_timeline.py', 'scripts/m695_drift.py',
            'alice/native/model.py', 'alice/native/config.py', 'training/m68_inference.py')
    sources = {pin['path']: pin for pin in replay_source_refs()}
    for name in ('m6_9_4/freeze-v1.json', 'm6_9_4/endpoint-lock-v1.json', 'm6_9_4/holdout-v2/result.json',
                 'm6_9_4/drift-v1/result.json', 'm6_9_5/reconstruct-v1/result.json'):
        target = ROOT / 'experiments' / name
        sources[str(target.relative_to(ROOT))] = ref(target)
    freeze = {'kind': 'alice.m695.frozen-protocol.v1', 'config': ref(CONFIG), 'suites': suites,
              'grounding_audit': ground, 'language_audit': language, 'replay_audits': replay,
              'code': {name: ref(ROOT / name) for name in code}, 'sources': sources,
              'created_unix': time.time(), 'historical_m652_gate': 'FAIL'}
    write_new(fresh_path(path), freeze)
    return suites


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(freeze_protocol(parser.parse_args().output)))
