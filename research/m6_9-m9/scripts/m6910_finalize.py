"""Summarize both frozen representations and verify the completed local comparison."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from scripts.m6910_evaluate import compare
from training.m68_evaluation import ref, write_new
from training.m6910_protocol import fresh, load_freeze, read_split
from training.m691_protocol import checked_ref, read


def error_attribution(rows):
    slices = {}
    for name, subset in [('all', rows), *((name, [row for row in rows if row['format_class'] == name])
            for name in ('well_formed', 'novel_format', 'malformed'))]:
        counts = Counter()
        for row in subset:
            if row['expected_status'] != 'value':
                counts[f'status/{row["expected_status"]}/total'] += 1
                counts[f'status/{row["expected_status"]}/wrong'] += int(not row['exact'])
                continue
            counts['answerable'] += 1
            if row['exact']:
                counts['end_to_end_correct'] += 1
                counts['equal_bytes_at_another_position'] += int(row.get('correct_span') is False)
            elif not row['candidate_present']:
                counts['candidate_miss'] += 1
            elif row['rank_correct']:
                counts['best_span_correct_but_status_overrides'] += 1
            elif row['status'] == 'value':
                counts['wrong_span_emitted'] += 1
            else:
                counts['wrong_span_and_noncopy_status'] += 1
        slices[name] = dict(counts)
    return slices


def _source_training(config, lock, train_case_ids):
    plan, records = config['training'], {}
    for source, receipt in lock['training'].items():
        verify = receipt['native_regression']
        if (verify['status'] != 'PASS' or verify['max_abs_logit_delta'] != 0 or not verify['frozen_parameters_without_gradients']
                or verify['cases'] != verify['identical_generation_token_and_stop_sequences']
                or verify['core_tensor_sha256_before'] != verify['core_tensor_sha256_after']):
            raise ValueError('Native Core invariance failed verification')
        trained = {}
        for seed, seed_receipt in receipt['fresh'].items():
            path = checked_ref(seed_receipt['optimizer_log'])
            updates = [json.loads(line) for line in path.read_text().splitlines()]
            names = [name for row in updates for name in row['case_ids']]
            expected = list(train_case_ids)
            random.Random(int(seed)).shuffle(expected)
            if (not len(updates) == seed_receipt['updates'] == plan['updates']
                    or len(set(names)) != plan['batch_size'] * len(updates)
                    or names != expected[:plan['batch_size']*plan['updates']]
                    or seed_receipt['skipped_rows'] != sum(row['missing_candidate_training'] for row in updates)):
                raise ValueError('Trained head used invalid source budget or reused data')
            for point in seed_receipt['readouts'].values():
                for layer in point['layers'].values():
                    checked_ref(layer['head']['weights'])
                    if layer['strict_reload'] != 'PASS':
                        raise ValueError('Head strict reload did not pass')
            trained[seed] = {key: seed_receipt[key] for key in ('updates', 'planned_fresh_rows', 'skipped_rows', 'timing', 'wall_s')}
        records[source] = {'overfit': receipt['overfit'], 'eligible_layers': receipt['eligible_layers'],
                           'trained': trained, 'native_regression': verify, 'resources': receipt['resources']}
    return records


def _systems(config, result):
    evaluation = result['evaluation']['final']
    arms = {}
    for name, subject in evaluation.items():
        summary = subject['summary']
        ranking = summary['metrics']['ranking_conditional']['value']
        arms[name] = {'gate': summary['gate'] if name.startswith('B-') else 'NOT_APPLIED',
                      'ranking': ('PASS' if ranking >= config['selection']['neural_ranking_min'] else 'FAIL')
                      if ranking is not None else 'NOT_APPLICABLE'}
    return arms


def finalize(args):
    config, frozen = load_freeze(args.freeze)
    result_pin = ref(args.result)
    result = read(checked_ref(result_pin))
    if (result['status'] != 'PASS' or result['freeze'] != ref(args.freeze) or result['cache_before'] != result['cache_after']
            or result['historical_holdouts'] != 'CLOSED' or result['historical_m652_gate'] != 'FAIL'):
        raise ValueError('Cannot summarize an incomplete or unqualified run')
    lock = read(checked_ref(result['dev_lock']))
    if lock['freeze'] != result['freeze'] or lock['kind'] != 'alice.m6910.dev-lock.v1' or not lock['locked_before_final']:
        raise ValueError('Missing recorded dev-only freeze for final evaluation')
    summary, traces, comparisons = {}, {}, {}
    coverage, gold_count = [], 0
    for split, subjects in result['evaluation'].items():
        gold = read_split(frozen, split, selection=lock)
        gold_count = sum(row['status'] == 'value' for row in gold) if split == 'final' else gold_count
        rows = {name: read(checked_ref(subject['raw'])) for name, subject in subjects.items()}
        if any([row['case_id'] for row in arm] != [row['case_id'] for row in gold] for arm in rows.values()):
            raise ValueError('Systems received different frozen inputs')
        traces[split] = {name: error_attribution(items) for name, items in rows.items() if name.startswith('B-')}
        concrete = {name: dict(result['paired'][split].get(name, {})) for name in rows}
        for name, items in rows.items():
            if name.startswith('B-D1-'):
                seed = name.split('-')[-1]
                for peer in ('A0', 'C', f'D0-{seed}', f'D1-{seed}', 'D1-69411'):
                    concrete[name][peer] = compare(rows[peer], items, config['evaluation'])
            if name.startswith('B-') and split == 'final':
                coverage.append(tuple(row['candidate_present'] for row in items if row['expected_status'] == 'value'))
        comparisons[split] = concrete
        summary[split] = {name: {'raw': subject['raw'], 'timing': subject['timing'], 'summary': subject['summary']}
                          for name, subject in subjects.items()}
    if coverage and (len(coverage[0]) != gold_count or any(item != coverage[0] for item in coverage[1:])):
        raise ValueError('Raw candidate generation diverged across frozen-head modes')
    if not coverage:
        from alice.native.tokenizer import NativeTokenizer
        from training.m6910_train import prepare_cases, label_positions
        final = read_split(frozen, 'final', selection=lock)
        tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
        prepared, invalid, _ = prepare_cases(final, tokenizer, config)
        coverage = [tuple(bool(label) for label, row in zip(label_positions(final, prepared, invalid), final, strict=True)
                          if row['status'] == 'value')]
    found = sum(coverage[0])
    criteria = {**result['criteria'], 'candidate_coverage': 'PASS' if found/gold_count >= config['gates']['candidate_recall']['limit'] else 'FAIL'}
    systems = _systems(config, result)
    trained = _source_training(config, lock, [row['case_id'] for row in read_split(frozen, 'train')])
    optional = [arm for name, arm in systems.items() if name.startswith('B-D1-')]
    primary = [arm for name, arm in systems.items() if name.startswith('B-A0-')]
    criteria.update(neural_ranking_frozen_D1='PASS' if optional and all(arm['ranking'] == 'PASS' for arm in optional)
                    else 'FAIL' if optional else 'NOT_EVALUATED_OVERFIT_GATE',
                    system_gate_frozen_D1='PASS' if optional and all(arm['gate'] == 'PASS' for arm in optional)
                    else 'FAIL' if optional else 'NOT_EVALUATED_OVERFIT_GATE',
                    neural_ranking_frozen_A0='PASS' if primary and all(arm['ranking'] == 'PASS' for arm in primary)
                    else 'FAIL' if primary else 'NOT_EVALUATED_OVERFIT_GATE',
                    system_gate_frozen_A0=result['criteria']['extractive_system_gate'])
    evaluated_rank = 'frozen_A0' if primary else 'frozen_D1'
    criteria['neural_ranking'] = criteria[f'neural_ranking_{evaluated_rank}']
    criteria['extractive_system_gate'] = criteria[f'system_gate_{evaluated_rank}']
    write_new(fresh(args.output), {'kind': 'alice.m6910.final.v1', 'status': 'PASS', 'run': result_pin,
        'freeze': result['freeze'], 'dev_lock': result['dev_lock'], 'criteria': criteria, 'system_statuses': systems,
        'system_gate_scope': evaluated_rank, 'finalizer_implementation': ref(Path(__file__)),
        'candidate_recall_final': {'available': found, 'answerable': gold_count, 'fraction': found/gold_count},
        'by_split': summary, 'error_attribution': traces, 'paired': comparisons, 'training': trained,
        'resources': result['resources'], 'runtime': result['runtime'], 'core_checkpoints': result['core_checkpoints'],
        'historical_holdouts': 'CLOSED', 'historical_m652_gate': 'FAIL'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('freeze', 'result', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    finalize(parser.parse_args())
