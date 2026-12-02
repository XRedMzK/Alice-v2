"""Freeze the diagnostic prerequisite, closed panels and preregistered matrix."""

import argparse
from pathlib import Path
import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, digest, fla_origin, read
from training.m694_protocol import checked_cache

EXPERIMENTS = ROOT / 'experiments/m6_9_6'
CONFIG = ROOT / 'configs/m6_9_6/experiment_v1.json'
LEGACY = ROOT / 'experiments/m6_9_5'


def fresh(path):
    path = Path(path).absolute()
    if path.resolve() != path or path == EXPERIMENTS or not path.is_relative_to(EXPERIMENTS) or path.exists():
        raise ValueError('Choose a fresh M6.9.6 local output')
    return path


def load_config():
    config = read(CONFIG)
    source = read(ROOT / config['training']['source_recipe'])
    if (config['source'] != source['source'] or config['tokenizer'] != source['tokenizer']
            or config['historical_m652_gate'] != 'FAIL' or config['historical_m695_decision'] != 'FAIL'
            or fla_origin()['commit'] != config['runtime']['fla_commit']
            or read(LEGACY / 'holdout-v1/result.json')['scaling_decision'] != 'FAIL'):
        raise ValueError('Historical source, gate or qualified FLA changed')
    for role in ('source', 'tokenizer'):
        checked_ref(config[role])
    return config, source['training']


def old_run(arm, seed):
    root = ROOT / 'experiments/m6_9_4'
    if arm == 'D' and seed in (69411, 69423):
        directory = 'B-extended-v1' if seed == 69411 else 'B-repeat-v1'
        return root / directory / 'result.json'
    if seed == 69411 and arm in 'ABC':
        return LEGACY / f'{arm}-v1/result.json'
    if seed == 69423 and arm == 'B':
        return LEGACY / 'repeat-v1/result.json'
    return None


def replay_pairs(config, seed):
    from collections import Counter
    from training.m695_language import build_replay_plan

    train = config['training']
    plans = [build_replay_plan(config['tokenizer'], seed + offset, train['replay_cycle_length'])
             for offset in (0, train['tail_replay_seed_offset'])]
    packets = (*plans[0].packets, *plans[1].packets)
    profiles = {}
    for index, source in enumerate(('clm', 'assistant')):
        rows = [row[0] for packet in packets for row in packet[index]]
        counts = Counter(rows)
        profiles[source] = {'positions': len(rows), 'documents': len(counts),
                            'max_presentations': max(counts.values()), 'ordered_ids_sha256': digest(rows)}
    return packets, {'cycles': [plan.audit for plan in plans], 'combined': profiles}


def freeze(args):
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m696_evaluate import panel_recipe
    from scripts.m696_statistics import exact_upper, noninferiority_power, paired_mcnemar_power
    from training.m695_language import replay_source_refs
    from training.m696_data import audit, canary_audit
    from training.m696_language import audit_independent_panels

    config, _ = load_config()
    diagnosis = read(args.diagnosis)
    if diagnosis['status'] != 'PASS':
        raise ValueError('The no-training error attribution must complete before freeze')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    seeds = config['training']['seeds']
    prior = {f'{arm}-{seed}': ref(path) for seed in seeds for arm in 'ABCD' if (path := old_run(arm, seed))}
    for key, pin in prior.items():
        result = read(checked_ref(pin))
        if result['status'] != 'PASS' or result['seed'] != int(key[2:]) or result['source'] != config['source']:
            raise ValueError('A historical warm start does not match the locked source or seed')
    datasets = audit(tokenizer, seeds=tuple(seeds))
    suites = {split: panel_recipe(split, tokenizer) for split in ('dev', 'holdout')}
    canary = canary_audit(tokenizer, config['canary']['seed'], updates=config['canary']['updates'])
    setting = config['evaluation']
    n = setting['holdout_groups']
    alpha = setting['ni_alpha_one_sided']
    margin = config['selection']['four_record_noninferiority_margin']
    power = {'n': n, 'margin': margin, 'one_sided_alpha': alpha,
             'zero_of_n_upper_95': exact_upper(0, n, .05), 'design_at_true_delta_zero': [],
             'interpretation': 'At least one seed failing is enough to withhold promotion. Individual bounds use the intersection–union construction for all-seed non-inferiority.'}
    for q in setting['expected_discordance']:
        power['design_at_true_delta_zero'].append({'discordance': q,
            'noninferiority_power': noninferiority_power(n, q, alpha=alpha, margin=margin)})
    # McNemar detects asymmetry and is reported separately from the NI bound.
    power['mcnemar_power_at_delta_0.04_q_0.08'] = paired_mcnemar_power(n, .06, .02)
    replay = {str(seed): replay_pairs(config, seed)[1] for seed in seeds}
    code = ('training/m696_protocol.py', 'training/m696_training.py', 'training/m696_data.py',
            'scripts/m696_evaluate.py', 'scripts/m696_statistics.py', 'scripts/m696_canary.py',
            'scripts/m696_select.py', 'scripts/m696_diagnose.py', 'training/m696_language.py', 'training/m696_dialogue.py',
            'training/m694_data.py', 'training/m694_training.py', 'training/m695_training.py',
            'training/m695_language.py', 'alice/native/model.py', 'alice/native/config.py')
    pins = {name: ref(ROOT / name) for name in code}
    sources = [*replay_source_refs(), ref(ROOT / config['training']['source_recipe']),
               ref(LEGACY / 'reconstruct-v1/result.json'), ref(LEGACY / 'holdout-v1/result.json'),
               ref(ROOT / 'experiments/m6_9_4/freeze-v1.json'), ref(ROOT / 'configs/m6_9_4/experiment_v1.json')]
    write_new(fresh(args.output), {'kind': 'alice.m696.freeze.v1', 'status': 'PASS', 'config': ref(CONFIG),
                  'diagnosis': ref(args.diagnosis), 'historical': prior, 'code': pins, 'inputs': sources,
                  'suites': suites, 'dataset_audit': datasets, 'language_audit': audit_independent_panels(tokenizer),
                  'canary_audit': canary, 'replay': replay,
                  'power': power, 'created_unix': time.time(), 'historical_m652_gate': 'FAIL',
                  'historical_m695_decision': 'FAIL'})


def load_freeze(path):
    config, old = load_config()
    frozen = read(path)
    if (frozen['kind'] != 'alice.m696.freeze.v1' or frozen['config'] != ref(CONFIG)
            or frozen['historical_m652_gate'] != 'FAIL' or frozen['historical_m695_decision'] != 'FAIL'):
        raise ValueError('Expected the unchanged local M6.9.6 freeze')
    for pin in [frozen['diagnosis'], *frozen['code'].values(), *frozen['inputs'], *frozen['historical'].values()]:
        checked_ref(pin)
    return config, frozen, old


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args())
