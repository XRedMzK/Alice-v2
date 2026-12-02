"""Dev-only weight selection, endpoint sealing, and preregistered holdout decision."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.m691_compare import evaluate_gates
from scripts.m69_compare import language
from training.m68_evaluation import ref, write_new
from training.m691_metrics import paired_deltas, score_panel
from training.m691_protocol import checked_ref, read
from training.m692_protocol import ROOT, fresh_path, load_freeze


def receipt(path, frozen_ref, *, panels):
    result = read(path)
    if (result['status'] != 'PASS' or result['freeze'] != frozen_ref
            or any(panel not in result['panels'] for panel in panels)
            or result['runtime']['backend'] != 'chunk' or result['runtime']['precision'] != 'bf16'):
        raise ValueError('Expected a complete evaluation with the frozen BF16 chunk runtime')
    checked_ref(result['checkpoint'])
    return result


def train_receipt(evaluation, frozen_ref):
    path = checked_ref(evaluation['checkpoint']).parent / 'result.json'
    trial = read(path)
    if trial['status'] != 'PASS' or trial['freeze'] != frozen_ref or trial['endpoint'] != evaluation['checkpoint']:
        raise ValueError('Evaluation checkpoint is not the endpoint of its training run')
    return path, trial


def select_weight(freeze_path, frozen, config, previews):
    frozen_ref = ref(freeze_path)
    trials = []
    for path in previews:
        ev = receipt(path, frozen_ref, panels=['dev'])
        trial_path, trial = train_receipt(ev, frozen_ref)
        expected = config['training']
        if (trial['arm'] != 'B' or trial['seed'] != expected['seed']
                or trial['optimizer_updates'] != expected['calibration_updates']):
            raise ValueError('Unexpected calibration preview')
        with (trial_path.parent / 'metrics.jsonl').open() as stream:
            observations = [json.loads(line) for line in stream]
        ratios = [row['weighted_rank_over_ce'] for row in observations if 'weighted_rank_over_ce' in row]
        ready = len(ratios) >= 3 and all(math.isfinite(value) and 0 < value <= 1 for value in ratios)
        dev = ev['panels']['dev']
        if dev['suite_sha256'] != frozen['dev_sha256']:
            raise ValueError('Calibration must use the frozen development split only')
        trials.append({'evaluation': ref(path), 'training': ref(trial_path), 'rank_weight': trial['rank_weight'],
                       'eligible': ready, 'gradient_ratios': ratios, **dev['base_pairs'],
                       'mean_margin': dev['teacher']['mean_margin']})
    if sorted(t['rank_weight'] for t in trials) != sorted(config['training']['calibration_weights']):
        raise ValueError('Both preregistered preview weights are required')
    eligible = [t for t in trials if t['eligible']]
    winner = max(eligible, key=lambda t: (t['correct_change'], t['both_full'], -t['wrong_neighbor'],
                                          t['mean_margin'], -t['rank_weight']), default=None)
    return {'kind': 'alice.m692.rank-selection.v1', 'status': 'PASS' if winner else 'BLOCKED',
            'freeze': frozen_ref, 'rank_weight': winner['rank_weight'] if winner else None, 'previews': trials}


def pilot_endpoints(freeze_path, frozen, config, selection_path, evaluations):
    frozen_ref = ref(freeze_path)
    selection = read(selection_path)
    if selection['status'] != 'PASS' or selection['freeze'] != frozen_ref:
        raise ValueError('Missing frozen dev ranking selection')
    records, trials = {}, {}
    for label, path in evaluations.items():
        value = receipt(path, frozen_ref, panels=['dev'])
        if value['panels']['dev']['suite_sha256'] != frozen['dev_sha256']:
            raise ValueError('Evaluation was not on the frozen development split')
        records[label] = value
        if label != 'source':
            _, trial = train_receipt(value, frozen_ref)
            seed = config['training']['replicate_seed' if label.endswith('2') else 'seed']
            weight = 0.0 if label.startswith('A') else selection['rank_weight']
            if (trial['arm'] != label[0] or trial['seed'] != seed or trial['rank_weight'] != weight
                    or trial['optimizer_updates'] != config['training']['updates']):
                raise ValueError('Unexpected controlled pilot endpoint')
            trials[label] = read(checked_ref(trial['plan']))
        elif value['checkpoint'] != frozen['sources']['m69']:
            raise ValueError('Development baseline differs from M6.9')
    if set(records) not in ({'source', 'A', 'B'}, {'source', 'A', 'B', 'A2', 'B2'}):
        raise ValueError('Expected source and a complete primary or replicated pair')
    for a, b in (('A', 'B'), ('A2', 'B2')):
        if a in trials and any(trials[a][key] != trials[b][key] for key in (
                'source', 'geometry', 'schedule_sha256', 'seen_groups', 'planned_targets_per_source',
                'language_replay', 'assistant_replay')):
            raise ValueError('Control and ranking branches differ in input schedule or target budgets')
    dev = {label: value['panels']['dev']['base_pairs'] for label, value in records.items()}
    pairs = [('source', 'A'), ('source', 'B'), ('A', 'B')]
    improved = [f'{b}-{a}' for a, b in pairs
                if dev[b]['correct_change'] - dev[a]['correct_change'] >= 2
                and dev[b]['wrong_neighbor'] <= dev[a]['wrong_neighbor']]
    return {'kind': 'alice.m692.pilot-dev.v1', 'freeze': frozen_ref, 'selection': ref(selection_path),
            'need_replication': bool(improved), 'positive_changes': improved, 'dev': dev,
            'evaluations': {name: ref(path) for name, path in evaluations.items()},
            'checkpoints': {name: ev['checkpoint'] for name, ev in records.items()}}


def finalize(pilot):
    if pilot['need_replication'] != ('A2' in pilot['checkpoints']):
        raise ValueError('Replicate the positive pilot before opening the holdout')
    return {**pilot, 'kind': 'alice.m692.final-endpoints.v1'}


def compare(freeze_path, frozen, config, lock_path, evaluations):
    frozen_ref, lock_ref = ref(freeze_path), ref(lock_path)
    lock = read(lock_path)
    if (lock['kind'] != 'alice.m692.final-endpoints.v1' or lock['freeze'] != frozen_ref
            or lock['checkpoints'].keys() != evaluations.keys()):
        raise ValueError('Holdout endpoints differ from the sealed manifest')
    subjects = {label: receipt(path, frozen_ref, panels=('holdout', 'seen', 'language', 'continuation'))
                for label, path in evaluations.items()}
    for name, ev in subjects.items():
        if (ev['final_lock'] != lock_ref or ev['checkpoint'] != lock['checkpoints'][name]
                or ev['panels']['holdout']['suite_sha256'] != frozen['holdout_sha256']):
            raise ValueError('Evaluated weights or holdout data are outside the planned comparison')
        panel = ev['panels']['holdout']
        with checked_ref(panel['records']).open() as stream:
            computed = score_panel((json.loads(line) for line in stream),
                                   seed=config['evaluation']['bootstrap_seed'],
                                   replicates=config['evaluation']['bootstrap_replicates'])
        if any(panel[key] != value for key, value in computed.items()):
            raise ValueError('Reported metrics differ from retained free generations')
    base = subjects['source']['panels']
    differences, gates = {}, {}
    for name, ev in subjects.items():
        if name == 'source':
            continue
        panel = ev['panels']
        diff = paired_deltas(base['holdout'], panel['holdout'])
        lang = language(base['language'], panel['language'])
        differences[f'{name}_minus_source'] = {'holdout': diff, 'language': lang}
        gates[name] = evaluate_gates(config, panel['holdout'], diff, lang)
    for a, b in (('A', 'B'), ('A2', 'B2')):
        if a in subjects:
            first, second = subjects[a]['panels'], subjects[b]['panels']
            differences[f'{b}_minus_{a}'] = {'holdout': paired_deltas(first['holdout'], second['holdout']),
                                             'language': language(first['language'], second['language'])}
    failed = {name: [key for key, test in tests.items() if test['status'] == 'FAIL'] for name, tests in gates.items()}
    status = 'FAIL' if any(failed[name] for name in failed if name.startswith('B')) else 'PASS'
    return {'kind': 'alice.m692.comparison.v1', 'status': status, 'freeze': frozen_ref, 'final_lock': lock_ref,
            'historical_m652_gate': 'FAIL', 'gates': gates, 'failed_gates': failed,
            'evaluations': {name: ref(path) for name, path in evaluations.items()},
            'differences': differences,
            'subjects': {name: {'checkpoint': ev['checkpoint'], **{
                split: {key: value for key, value in panel.items() if key != 'cluster_counts'}
                for split, panel in ev['panels'].items()}} for name, ev in subjects.items()}}


def named_paths(values):
    pairs = [part.split('=', 1) for part in values]
    result = {key: Path(value) for key, value in pairs}
    if len(result) != len(pairs):
        raise ValueError('Repeated subject label')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'pilot', 'seal', 'compare'))
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--preview', action='append', default=[], type=Path)
    parser.add_argument('--dev', action='append', default=[])
    parser.add_argument('--evaluation', action='append', default=[])
    args = parser.parse_args()
    frozen = load_freeze(args.freeze)
    config = read(checked_ref(frozen['config']))
    if args.action == 'select':
        result = select_weight(args.freeze, frozen, config, args.preview)
    elif args.action in ('pilot', 'seal'):
        result = pilot_endpoints(args.freeze, frozen, config, args.selection, named_paths(args.dev))
        if args.action == 'seal':
            result = finalize(result)
    else:
        result = compare(args.freeze, frozen, config, args.lock, named_paths(args.evaluation))
    write_new(fresh_path(args.output), result)
    print(json.dumps({key: result[key] for key in ('kind', 'status', 'rank_weight', 'need_replication', 'failed_gates')
                      if key in result}), flush=True)
