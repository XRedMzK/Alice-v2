"""Compare the frozen M6.9 pilot with M6.8 and apply the preregistered gates."""

import argparse
import json
import os
from pathlib import Path
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.m68_evaluation import ref, write_new

EXPERIMENTS = ROOT / 'experiments/m6_9'
PROTOCOL = ROOT / 'configs/m6_9/pilot_protocol_v1.json'
ARCHIVE = ROOT / 'docs/evidence/m6_8/final-test-candidate-v1/result.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked(reference):
    path = ROOT / reference['path']
    if ref(path) != reference:
        raise ValueError(f'Evidence reference changed: {path}')
    return path


def change(baseline, pilot):
    delta = pilot - baseline if baseline is not None and pilot is not None else None
    return {'baseline': baseline, 'pilot': pilot, 'delta': delta}


def rate(before, after, total):
    return {**change(before, after), 'total': total,
            'baseline_accuracy': before / total if total else None,
            'pilot_accuracy': after / total if total else None,
            'delta_accuracy': (after - before) / total if total else None}


def metrics(baseline, pilot):
    if baseline.keys() != pilot.keys():
        raise ValueError('Compared metric groups differ')
    result = {}
    for key, before in baseline.items():
        after = pilot[key]
        if key == 'first_token_errors':
            result[key] = {name: change(before.get(name, 0), after.get(name, 0))
                           for name in sorted(before.keys() | after.keys())}
        elif isinstance(before, dict) and 'total' in before:
            if before['total'] != after['total']:
                raise ValueError(f'Compared denominator differs: {key}')
            result[key] = rate(before['count'], after['count'], before['total'])
        elif isinstance(before, dict):
            result[key] = metrics(before, after)
        else:
            if key == 'cases' and before != after:
                raise ValueError('Compared group sizes differ')
            result[key] = change(before, after)
    return result


def grounding(baseline, pilot):
    if baseline['suite_sha256'] != pilot['suite_sha256']:
        raise ValueError('Grounding case identities differ')
    checked(baseline['records'])
    checked(pilot['records'])
    fields = ('all', 'paired', 'by_category', 'by_language', 'by_key_kind')
    return {
        **metrics({key: baseline[key] for key in fields}, {key: pilot[key] for key in fields}),
        'suite_sha256': baseline['suite_sha256'],
    }


def language(baseline, pilot):
    def panel_ce(report, kind):
        return {key: value['total']['ce'] for key, value in report[kind]['panels'].items()}

    before, after = (read(checked(panel['records'])) for panel in (baseline, pilot))
    kinds = ('ordinary', 'narrative', 'independent')
    if (before['frozen_plan'] != after['frozen_plan'] or any(
            before[kind]['panel_manifest_sha256'] != after[kind]['panel_manifest_sha256'] for kind in kinds)):
        raise ValueError('Language validation plans differ')
    fields = ('macro_ce', 'narrative_ce', 'by_domain', 'independent_ce')
    result = metrics({key: baseline[key] for key in fields}, {key: pilot[key] for key in fields})
    result['per_panel'] = {kind: metrics(panel_ce(before, kind), panel_ce(after, kind))
                           for kind in ('ordinary', 'narrative')}
    return result


def continuation(baseline, pilot):
    def read_samples(panel):
        rows = [json.loads(line) for line in checked(panel['records']).read_text().splitlines()]
        return {(row['id'], row['mode'], row['seed']): row for row in rows}

    def narrative(rows):
        cases = [row for row in rows.values() if row['task'] == 'narrative']
        repeats = [row['metrics']['repeated_fourgram_fraction'] for row in cases]
        repeats = [fraction for fraction in repeats if fraction is not None]
        return {'cases': len(cases), 'repetition_defined_cases': len(repeats),
                'repeated_fourgram_fraction': fmean(repeats) if repeats else None}

    before, after = read_samples(baseline), read_samples(pilot)
    if (len(before) != 34 or before.keys() != after.keys() or any(
            before[key]['prompt_ids'] != after[key]['prompt_ids'] for key in before)):
        raise ValueError('Frozen continuation samples differ')
    fields = ('all', 'by_mode', 'ordinary_user', 'real_text_continuation')
    return {
        **metrics({key: baseline[key] for key in fields}, {key: pilot[key] for key in fields}),
        'narrative': metrics(narrative(before), narrative(after)),
    }


def historical(baseline, pilot):
    if baseline['protocol'] != pilot['protocol']:
        raise ValueError('M6.8 final protocols differ')
    checked(baseline['protocol'])
    checked(baseline['records'])
    checked(pilot['records'])
    result = metrics({key: baseline[key] for key in ('all', 'by_mode', 'by_category', 'counters')},
                     {key: pilot[key] for key in ('all', 'by_mode', 'by_category', 'counters')})
    before, after = baseline['all'], pilot['all']
    for key, denominator in (('EOS', 'cases'), ('objective_correct', 'objective_cases'),
                             ('context_first_word_correct', 'context_cases')):
        if before[denominator] != after[denominator]:
            raise ValueError(f'M6.8 denominator changed: {denominator}')
        result['all'][key] = rate(before[key], after[key], before[denominator])
    result['reproduction'] = baseline['reproduction']
    return result


def gates(selection, development, holdout, m68, validation, continuations):
    def check(rule, value, *, minimum=False):
        limit = selection[rule]
        passed = value is not None and (value >= limit if minimum else value <= limit)
        return {'rule': rule, 'value': value, 'limit': limit, 'operator': '>=' if minimum else '<=',
                'status': 'PASS' if passed else 'FAIL'}

    def ground_checks(panel):
        overall = panel['all']
        return {
            'full_answer_gain': check('grounding_dev_greedy_full_answer_absolute_gain_min',
                                      overall['full_answer_correct']['delta_accuracy'], minimum=True),
            'first_word_gain': check('grounding_dev_greedy_fact_first_word_absolute_gain_min',
                                     overall['fact_first_word_correct']['delta_accuracy'], minimum=True),
            'value_swap_pair_gain': check('grounding_dev_greedy_complete_value_swap_pairs_gain_min',
                                          panel['paired']['value_swap']['both_full']['delta'], minimum=True),
            'absence_drop': check('grounding_dev_greedy_absence_accuracy_absolute_drop_max',
                                  -overall['absence_correct']['delta_accuracy']),
        }

    return {
        'development': ground_checks(development),
        'holdout': ground_checks(holdout),
        'preservation': {
            'm68_EOS_drop': check('historical_m68_final_EOS_count_drop_max', -m68['all']['EOS']['delta']),
            'language_macro_CE_delta': check('language_macro_CE_delta_max', validation['macro_ce']['delta']),
            **{f'language_{name}_CE_delta': check('language_each_primary_category_CE_delta_max', ce['delta'])
               for name, ce in validation['by_domain'].items()},
            'narrative_CE_delta': check('language_narrative_CE_delta_max', validation['narrative_ce']['delta']),
            'narrative_repeated_fourgram_delta': check('narrative_repeated_fourgram_fraction_delta_max',
                continuations['narrative']['repeated_fourgram_fraction']['delta']),
        },
    }


def compare(baseline_path, pilot_path, holdout_path):
    baseline, pilot, holdout = (read(path) for path in (baseline_path, pilot_path, holdout_path))
    for receipt in (baseline, pilot, holdout):
        expected = {'status': 'PASS', 'backend': 'chunk', 'precision': 'bf16',
                    'optimizer_updates': 0, 'Bridge': False, 'Memory': False}
        if any(receipt[key] != value for key, value in expected.items()):
            raise ValueError('All readouts must have completed with matching chunk/BF16 settings')
    before, after = baseline['baseline'], pilot['pilot']
    before_info, after_info = before['checkpoint'], after['checkpoint']
    if after_info['origin'] != before_info:
        raise ValueError('Pilot and baseline do not share the same source checkpoint')
    freeze_path = holdout_path.parent / 'holdout-freeze.json'
    freeze = read(freeze_path)
    for name, expected in (('baseline', before_info), ('pilot', after_info)):
        if holdout[name]['checkpoint'] != expected or freeze[name] != expected['checkpoint']:
            raise ValueError(f'Holdout {name} does not match the frozen comparison checkpoint')
    selection = read(PROTOCOL)['selection']
    plan = read(checked(after_info['plan']))
    if plan['protocol'] != ref(PROTOCOL) or plan['selection'] != selection:
        raise ValueError('Gate thresholds differ from the frozen pilot plan')
    if (freeze['dataset'] not in plan['training_code'] or freeze['tokenizer'] != plan['tokenizer']
            or freeze['backend'] != 'chunk' or freeze['precision'] != 'bf16'):
        raise ValueError('Holdout dataset, tokenizer, or runtime does not match the pilot protocol')

    baseline_panels, pilot_panels = before['panels'], after['panels']
    development = grounding(baseline_panels['development'], pilot_panels['development'])
    independent = grounding(holdout['baseline']['panels']['holdout'], holdout['pilot']['panels']['holdout'])
    if development['suite_sha256'] == independent['suite_sha256']:
        raise ValueError('The independent holdout must differ from development')
    m68 = historical(baseline_panels['m68-final'], pilot_panels['m68-final'])
    archived = read(ARCHIVE)
    if archived['source_checkpoint'] != before_info['checkpoint']:
        raise ValueError('Archived M6.8 readout is from a different checkpoint')
    m68['historical_archived_baseline'] = {'ref': ref(ARCHIVE), **archived['behavior']['all']}
    validation = language(baseline_panels['language'], pilot_panels['language'])
    continuations = continuation(baseline_panels['continuation'], pilot_panels['continuation'])
    checks = gates(selection, development, independent, m68, validation, continuations)
    failed = [f'{group}.{name}' for group, values in checks.items() for name, check in values.items()
              if check['status'] == 'FAIL']
    return {
        'kind': 'alice.m69.pilot-comparison.v1', 'status': 'FAIL' if failed else 'PASS',
        'gates': checks, 'failed_gates': failed, 'protocol': ref(PROTOCOL),
        'evidence': {name: ref(path) for name, path in (
            ('baseline', baseline_path), ('pilot', pilot_path), ('holdout', holdout_path), ('holdout_freeze', freeze_path),
        )},
        'development': development, 'holdout': independent, 'm68_final': m68,
        'language': validation, 'continuation': continuations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'pilot', 'holdout', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    path = args.output.absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS) or path.exists():
        parser.error('Choose a new comparison receipt under experiments/m6_9')
    result = compare(args.baseline, args.pilot, args.holdout)
    os.umask(0o077)
    write_new(path, result)
    print(json.dumps({'status': result['status'], 'gates': result['gates']}, indent=2))


if __name__ == '__main__':
    main()
