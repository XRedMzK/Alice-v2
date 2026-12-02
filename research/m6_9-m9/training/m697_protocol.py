"""Preregistration and independent packet checks for M6.9.7."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, fla_origin, read
from training.m694_protocol import checked_cache


CONFIG = ROOT / 'configs/m6_9_7/experiment_v1.json'
EXPERIMENTS = ROOT / 'experiments/m6_9_7'
LEGACY = ROOT / 'experiments/m6_9_6'


def fresh(path):
    path = Path(path).absolute()
    if path.resolve() != path or path == EXPERIMENTS or not path.is_relative_to(EXPERIMENTS) or path.exists():
        raise ValueError('Choose a fresh local M6.9.7 result path')
    return path


def load_config():
    config = read(CONFIG)
    protocol = config['training']
    ancestor = read(ROOT / protocol['source_recipe'])
    historical = read(ROOT / protocol['historical_recipe'])
    if (config['kind'] != 'alice.m697.hard-binding.v1' or config['historical_m652_gate'] != 'FAIL'
            or config['historical_m696_decision'] != 'FAIL'
            or fla_origin()['commit'] != config['runtime']['fla_commit']
            or any(config[key] != ancestor[key] or config[key] != historical[key] for key in ('source', 'tokenizer'))
            or ancestor['training']['optimizer'] != historical['training']['optimizer']
            or ancestor['training']['kl_temperature'] != 2.0 or protocol['kl_weight'] != 0.30
            or read(LEGACY/'holdout-v1/result.json')['scaling_decision'] != 'FAIL'):
        raise ValueError('Source artifacts, ancestor decisions or inherited settings changed')
    for field in ('source', 'tokenizer'):
        checked_ref(config[field])
    return config, ancestor['training']


def _ground_manifest(path, packets, readouts, tolerance):
    totals, endpoints, gaps = Counter(), {}, Counter()
    with path.open('x', encoding='utf-8') as journal:
        for row, _, _ in packets:
            step = row['step']
            for field in ('targets', 'reference_targets'):
                totals[field] += row[field]
            gaps[row['targets'] - row['reference_targets']] += 1
            journal.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            if step in readouts:
                gap = (totals['targets'] - totals['reference_targets']) / totals['reference_targets']
                if abs(gap) > tolerance:
                    raise ValueError(f'{path.name} differs from the grounding target budget by {gap:.3%} at step {step}')
                endpoints[str(step)] = {**totals, 'signed_gap': gap}
    if set(endpoints) != {str(step) for step in readouts}:
        raise ValueError('The packet manifest omitted a frozen checkpoint')
    return {'records': ref(path), 'endpoints': endpoints, 'per_packet_target_gap_histogram': dict(sorted(gaps.items()))}


def _replay_manifest(path, packets):
    documents, steps = Counter(), 0
    with path.open('x', encoding='utf-8') as journal:
        for row, _ in packets:
            journal.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            steps += 1
            documents.update(row['ids'])
    return {'records': ref(path), 'steps': steps, 'documents': len(documents),
            'presentations': sum(documents.values()), 'max_presentations': max(documents.values())}


def power_design(config):
    from scripts.m696_statistics import exact_upper, noninferiority_power, paired_mcnemar_power

    evaluation, selection = config['evaluation'], config['selection']
    n = evaluation['holdout_groups']
    alpha = evaluation['ni_alpha_one_sided']
    margin = selection['four_record_noninferiority_margin']
    scenarios = []
    for q in evaluation['expected_discordance']:
        scenarios.append({'discordance': q,
            'ni_power_at_equality': noninferiority_power(n, q, alpha=alpha, margin=margin),
            'ni_power_at_true_gain_0.03': noninferiority_power(n, q, true_difference=.03, alpha=alpha, margin=margin),
            'mcnemar_power_at_true_gain_0.04': paired_mcnemar_power(n, (q + .04) / 2, (q - .04) / 2)})
    return {'n_paired_four_record': n, 'ni_alpha': alpha, 'ni_margin': margin, 'power_target': evaluation['power_target'],
            'scenarios': scenarios, 'group_risk_upper_95_at_zero_events': exact_upper(0, n, .05),
            'scope': 'Power is for each paired seed contrast on the full 512-group four-record panel. Critical slices '
                     'have smaller samples. Groups reused across seeds are not pooled. All-seed promotion applies '
                     'the intersection–union rule. McNemar and non-inferiority address different hypotheses.'}


def freeze_protocol(args):
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m697_evaluate import persist_panel
    from training.m695_language import replay_source_refs
    from training.m697_data import audit
    from training.m697_language import audit_independent_panels
    from training.m697_training import ground_steps, replay_schedule
    from training.m69_training import ASSISTANT_REPLAY, CLM_REPLAY

    config, _ = load_config()
    historical_audit = read(args.audit)
    if (historical_audit['status'] != 'PASS'
            or historical_audit['summary']['affected_groups'] != 18
            or historical_audit['cache_before'] != historical_audit['cache_after']):
        raise ValueError('Finish the zero-update M6.9.6 error audit before freezing the new matrix')
    out, schedule_dir = fresh(args.output), fresh(args.schedules)
    schedule_dir.mkdir()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    training = config['training']
    seeds, readouts = tuple(training['seeds']), training['readouts']
    limit = training['max_grounding_relative_gap']
    datasets = audit(tokenizer, seeds=seeds)
    suites = {split: persist_panel(split, tokenizer, seeds, schedule_dir/f'{split}-scored-inputs.json')
              for split in ('dev', 'holdout')}
    budgets, plans = power_design(config), {}
    for seed in seeds:
        grounding = {stream: _ground_manifest(schedule_dir/f'{seed}-{stream}.jsonl',
                      ground_steps(config, tokenizer, seed, stream), readouts, limit)
                     for stream in ('original', 'hard')}
        replay = {mode: _replay_manifest(schedule_dir/f'{seed}-{mode}.jsonl',
                   replay_schedule(config, tokenizer, seed, mode)) for mode in ('historical_replay', 'reference_kl')}
        if any(item['steps'] != training['updates'] for item in replay.values()):
            raise ValueError('Replay duration differs from the main matrix')
        plans[str(seed)] = {'grounding': grounding, 'replay': replay}
        print(f'{seed} frozen, grounding targets {grounding["original"]["endpoints"]["1024"]["targets"]} / '
              f'{grounding["hard"]["endpoints"]["1024"]["targets"]}', flush=True)
    steps = config['selection']['ablation_steps']
    focus = {name: _ground_manifest(schedule_dir/f'{seeds[0]}-focus-{name}.jsonl',
                ground_steps(config, tokenizer, seeds[0], 'hard', steps=steps, focus=name), (steps,), limit)
             for name in ('hard_key', 'hard_value')}
    plans[str(seeds[0])]['focused'] = focus
    code = ('training/m697_protocol.py', 'training/m697_training.py', 'training/m697_data.py',
            'scripts/m697_evaluate.py', 'scripts/m697_holdout.py', 'scripts/m697_select.py', 'scripts/m696_statistics.py',
            'scripts/m696_diagnose.py', 'scripts/m696_evaluate.py', 'training/m697_language.py', 'training/m697_dialogue.py',
            'training/m694_data.py', 'training/m694_training.py', 'training/m695_training.py', 'training/m695_language.py',
            'alice/native/model.py', 'alice/native/config.py')
    inputs = [ref(ROOT / training['source_recipe']), ref(ROOT / training['historical_recipe']),
              ref(CLM_REPLAY), ref(ASSISTANT_REPLAY), *replay_source_refs(),
              *(ref(LEGACY / filename) for filename in ('freeze-v1.json', 'selection-v1.json', 'holdout-v1/result.json'))]
    write_new(out, {'kind': 'alice.m697.freeze.v1', 'status': 'PASS', 'config': ref(CONFIG), 'audit': ref(args.audit),
                    'suites': suites, 'schedules': plans, 'dataset_audit': datasets, 'power': budgets,
                    'language_audit': audit_independent_panels(tokenizer),
                    'code': {name: ref(ROOT / name) for name in code}, 'inputs': inputs, 'created_unix': time.time(),
                    'historical_m652_gate': 'FAIL', 'historical_m696_decision': 'FAIL'})


def load_freeze(path):
    config, recipe = load_config()
    frozen = read(path)
    if (frozen['kind'] != 'alice.m697.freeze.v1' or frozen['config'] != ref(CONFIG) or frozen['status'] != 'PASS'
            or frozen['historical_m652_gate'] != 'FAIL' or frozen['historical_m696_decision'] != 'FAIL'):
        raise ValueError('Expected the unchanged M6.9.7 preregistration')
    for pin in [frozen['audit'], *frozen['code'].values(), *frozen['inputs']]:
        checked_ref(pin)
    return config, frozen, recipe


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('audit', 'output', 'schedules'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    freeze_protocol(parser.parse_args())
