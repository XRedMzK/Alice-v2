"""Verify nominal and semantic training diversity using M6.9–M6.9.3 receipts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m69_grounding import build_cases as build_m69
from training.m69_grounding import suite_sha256


EXPERIMENTS = ROOT / 'experiments'


def multiplicities(items):
    return dict(sorted(Counter(Counter(items).values()).items()))


def context(case):
    # M6.9 adds the question, response format and missing rule as three trailing lines.
    return case.context if hasattr(case, 'context') else case.prompt.rsplit('\n', 3)[0]


def row_identity(case):
    return case.language, case.prompt, case.answer


def base_mappings(cases):
    base = defaultdict(set)
    for case in cases:
        if case.category == 'retrieval':
            base[case.language, case.group_id].update(case.facts)
    if set(group for _, group in base) != {case.group_id for case in cases}:
        raise ValueError('Every presented group must include a base retrieval row')
    return {group: (lang, tuple(sorted(facts))) for (lang, group), facts in base.items()}


def profile(cases):
    base = base_mappings(cases)
    verified_bindings = {(c.language, key, value) for c in cases for key, value in c.facts}
    archive_bindings = {(c.language, getattr(c, 'archive_key', c.query_key), c.distractor_value)
                        for c in cases if c.distractor_value is not None}
    return {
        'group_ids': len(base),
        'canonical_base_mappings': len(set(base.values())),
        'group_ids_per_canonical_base_mapping': multiplicities(base.values()),
        'rows': len(cases),
        'case_ids': len({c.case_id for c in cases}),
        'distinct_supervised_rows': len({row_identity(c) for c in cases}),
        'distinct_prompts': len({c.prompt for c in cases}),
        'rendered_fact_contexts': len({(c.language, context(c)) for c in cases}),
        'ordered_verified_mappings': len({(c.language, c.facts) for c in cases}),
        'unordered_verified_mappings': len({(c.language, tuple(sorted(c.facts))) for c in cases}),
        'individual_verified_bindings': len(verified_bindings),
        'individual_archive_bindings': len(archive_bindings),
        'suite_sha256': suite_sha256(cases),
    }


def read_run(relative, *, steps_field='optimizer_updates'):
    folder = EXPERIMENTS / relative
    pins = {key: ref(folder / name) for key, name in
            (('receipt', 'result.json'), ('journal', 'metrics.jsonl'))}
    receipt = read(checked_ref(pins['receipt']))
    pins['plan'] = receipt['plan']
    plan = read(checked_ref(pins['plan']))
    with checked_ref(pins['journal']).open(encoding='utf-8') as stream:
        journal = [json.loads(line) for line in stream]
    if receipt['status'] != 'PASS' or receipt[steps_field] != len(journal) or not journal:
        raise ValueError(f'Missing completed update evidence in {relative}')
    if [line['update'] if 'update' in line else line['step'] for line in journal] != list(range(1, len(journal) + 1)):
        raise ValueError(f'Non-contiguous journal in {relative}')
    return plan, receipt, journal, pins


def check_schedule(schedule, journal):
    if len(schedule) != len(journal) or any(
            any(actual[key] != value for key, value in planned.items())
            for planned, actual in zip(schedule, journal, strict=True)):
        raise ValueError('Completed journal differs from hashed schedule')


def presentation(cases, by_step, targets, *, contrastive=False):
    lookup = {case.case_id: case for case in cases}
    rows = [lookup[case_id] for step in by_step for case_id in step]
    unique = tuple(dict.fromkeys(rows))
    base = base_mappings(unique)
    exposures = [group for step in by_step for group in {lookup[case_id].group_id for case_id in step}]
    result = {
        'optimizer_updates': len(by_step),
        'used': profile(unique),
        'grounding_supervised_row_exposures': len(rows),
        'grounding_supervised_tokens': targets,
        'group_step_exposures': len(exposures),
        'group_ids_by_step_exposure_count': multiplicities(exposures),
        'canonical_base_mappings_by_step_exposure_count': multiplicities(base[group] for group in exposures),
        'supervised_rows_by_exposure_count': multiplicities(row_identity(case) for case in rows),
    }
    if contrastive:
        positives = [c for c in rows if c.value is not None]
        negative = {(c.language, c.prompt, next(v for k, v in c.facts if k != c.query_key) + c.answer[len(c.value):])
                    for c in positives}
        result['negative_forward_row_exposures'] = len(positives)
        result['distinct_negative_rows'] = len(negative)
    return result, unique


def legacy_run(relative, cases, *, arm=None):
    plan, receipt, journal, pins = read_run(relative)
    schedule = plan['schedule'] if arm is None else plan['schedule'][arm]
    if arm is not None and suite_sha256(cases) != plan['training_sha256'][arm]:
        raise ValueError(f'M6.9.1 {arm} generator differs from saved suite')
    check_schedule(schedule, journal)
    targets = sum(row['supervised_targets']['grounding'] for row in journal)
    key = 'supervised_targets_by_source' if arm is None else 'physical_supervised_targets_by_source'
    if targets != receipt[key]['grounding']:
        raise ValueError('Grounding supervised tokens disagree with completed receipt')
    result, unique = presentation(cases, [row['grounding_case_ids'] for row in journal], targets)
    return {'evidence': pins, **result}, unique


def contrastive_run(relative, cases):
    plan, receipt, journal, pins = read_run(relative)
    if suite_sha256(cases) != plan['training_sha256']:
        raise ValueError('M6.9.2 generator differs from saved suite')
    check_schedule(plan['schedule'], journal)
    targets = sum(row['targets']['grounding'] for row in journal)
    if targets != receipt['physical_supervised_targets_by_source']['grounding']:
        raise ValueError('Contrastive grounding supervised tokens disagree with completed receipt')
    result, unique = presentation(cases, [row['positive_ids'] + row['absence_ids'] for row in journal], targets,
                                  contrastive=True)
    if set(base_mappings(unique)) != set(plan['seen_groups']):
        raise ValueError('Contrastive seen group receipt differs from actual supervised rows')
    return {'evidence': pins, 'ranking_weight': plan['rank_weight'], **result}, unique


def by_group(cases, presented_groups):
    lookup = defaultdict(list)
    for case in cases:
        lookup[case.group_id].append(case.case_id)
    return [[case_id for group in step for case_id in lookup[group]] for step in presented_groups]


def fixed_overfit(tokenizer):
    from training.m693_data import build_cases

    plan, receipt, journal, pins = read_run('m6_9_3/overfit-v2', steps_field='steps')
    phases, phase_datasets = {}, {}
    for level in (1, 2):
        key = str(level)
        cases = build_cases('train', level, tokenizer)
        actual = [row for row in journal if row['level'] == level]
        scheduled = plan['schedule'][key][:len(actual)]
        check_schedule([{k: row[k] for k in ('groups', 'targets')} for row in scheduled], actual)
        planned_ids = {(group, case_id) for group, ids in plan['case_ids'][key].items() for case_id in ids}
        if (suite_sha256(cases) != plan['case_sha256'][key]
                or {(c.group_id, c.case_id) for c in cases} != planned_ids):
            raise ValueError(f'M6.9.3 L{level} generator differs from saved suite')
        result, unique = presentation(cases, by_group(cases, [row['groups'] for row in actual]),
                                      sum(row['targets'] for row in actual))
        phases[f'L{level}'] = result
        phase_datasets[level] = unique
    if sum(phase['grounding_supervised_tokens'] for phase in phases.values()) != receipt['supervised_targets']:
        raise ValueError('M6.9.3 total supervised tokens differ from receipt')
    replay, replay_receipt, replay_journal, replay_pins = read_run('m6_9_3/replay-v1')
    used_groups = [row['groups'] for row in journal if row['level'] == 2]
    if (replay['source_transition'] != receipt['transition'] or replay_receipt['parent_gate'] != pins['receipt']
            or replay['grounding_sha256'] != plan['case_sha256']['2']
            or replay['grounding_groups'] != used_groups or len(replay_journal) != len(used_groups)
            or replay_receipt['targets']['grounding'] != phases['L2']['grounding_supervised_tokens']):
        raise ValueError('M6.9.3 replay schedule differs from actual L2')
    replay_stats, _ = presentation(phase_datasets[2], by_group(phase_datasets[2], replay['grounding_groups']),
                                  replay_receipt['targets']['grounding'])
    joined = tuple(c for cases in phase_datasets.values() for c in cases)
    exposures = [group for row in journal for group in row['groups']]
    return {
        'evidence': pins, 'no_replay_phases': phases, 'overfit_joined': profile(joined),
        'overfit_group_step_exposures': len(exposures),
        'overfit_group_ids_by_step_exposure_count': multiplicities(exposures),
        'replay_L2': {'evidence': replay_pins, **replay_stats},
        'across_phases_and_replay_group_ids_by_step_exposure_count': multiplicities(
            exposures + [group for step in replay['grounding_groups'] for group in step]),
    }


def overlaps(first, second):
    return {
        'group_ids': len(set(base_mappings(first)) & set(base_mappings(second))),
        'canonical_base_mappings': len(set(base_mappings(first).values()) & set(base_mappings(second).values())),
        'supervised_rows': len({row_identity(c) for c in first} & {row_identity(c) for c in second}),
    }


def audit(output):
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_data import build_training_cases as build_m691
    from training.m692_data import build_training_cases as build_m692

    tokenizer_path = ROOT / 'models/m3_tokenizer/tokenizer.json'
    tokenizer = NativeTokenizer(tokenizer_path)
    m69 = build_m69('train')
    pilot, _ = legacy_run('m6_9/pilot-v1', m69)
    m691_arms, m691_used = {}, {}
    for arm in ('A', 'B'):
        pool = build_m691(arm, tokenizer)
        run, used = legacy_run(f'm6_9_1/train-v1/{arm}', pool, arm=arm)
        m691_arms[arm] = {'generated': profile(pool), **run}
        m691_used[arm] = used
    m692_run_names = {'A': 'A-v1', 'B': 'B-v1', 'calibration_low': 'preview-low-v1',
                      'calibration_high': 'preview-high-v1'}
    m692_arms, m692_used = {}, {}
    for arm, name in m692_run_names.items():
        folder = f'm6_9_2/{name}'
        plan = read(EXPERIMENTS / folder / 'plan.json')
        pool = build_m692(tokenizer, seed=plan['protocol']['data_seed'])
        if arm == 'A':
            m692_pool = profile(pool)
        run, used = contrastive_run(folder, pool)
        m692_arms[arm], m692_used[arm] = run, used
    result = {
        'kind': 'alice.m694.historical-diversity-audit.v1',
        'tokenizer': ref(tokenizer_path),
        'code': {str(p.relative_to(ROOT)): ref(p) for p in [Path(__file__).resolve(), *(
            ROOT / 'training' / f'{name}.py' for name in ('m69_grounding', 'm691_data', 'm692_data', 'm693_data'))]},
        'definitions': {
            'group_ids': 'Generator group identifiers, deduplicated across views and questions',
            'canonical_base_mappings': 'Language and order-independent verified associations from retrieval rows; L1 joins both single-record views',
            'rendered_fact_contexts': 'Language and actual rendered block before question, including an archive if present',
            'unordered_verified_mappings': 'Language and order-independent associations over all presented verified fact contexts',
            'individual_verified_bindings': 'Distinct (language, key, value) triples across presented verified records',
            'group_step_exposures': 'One presentation per group per completed optimizer update, even with multiple rows',
            'multiplicities': 'Dictionary whose keys are presentations per identity and whose values are counts of distinct identities',
            'negative_rows': 'Contrastive distractor answer rows present in forward; A has zero ranking weight and both arms mask these out of CE',
        },
        'M6.9': {'generated': profile(m69), 'pilot': pilot},
        'M6.9.1': {**m691_arms, 'A_vs_B': overlaps(m691_used['A'], m691_used['B'])},
        'M6.9.2': {'generated': m692_pool, **m692_arms, 'A_vs_B': overlaps(m692_used['A'], m692_used['B']),
                   'calibrations_vs_B': {arm: overlaps(m692_used[arm], m692_used['B'])
                                        for arm in ('calibration_low', 'calibration_high')}},
        'M6.9.3': fixed_overfit(tokenizer),
    }
    write_new(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output.absolute()
    if output.parent != EXPERIMENTS / 'm6_9_4' or output.resolve() != output or output.exists():
        parser.error('Choose a new file in experiments/m6_9_4')
    output.parent.mkdir(parents=True, exist_ok=True)
    audit(output)


if __name__ == '__main__':
    main()
