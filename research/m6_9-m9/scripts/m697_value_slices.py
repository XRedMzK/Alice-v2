"""Analyze the already-scored Russian short-value pairs at fixed BPE width."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.m696_statistics import paired_binary
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m697_protocol import fresh, load_freeze


def _scan(pin, by_group):
    groups = defaultdict(list)
    with checked_ref(pin).open(encoding='utf-8') as trace:
        for line in trace:
            row = json.loads(line)
            group = row['group_id']
            if group in by_group and row['view'] == '4_verified':
                groups[group].append(row)
    if set(groups) != set(by_group) or any(len(rows) != 2 for rows in groups.values()):
        raise ValueError('Each predeclared target group must have both observed four-record answers')
    entries = defaultdict(list)
    for group, rows in groups.items():
        choices = {row['key_slot'] for row in rows}
        width = by_group[group]
        if choices != {0, 1} or any(row['reference_value_bpe_tokens'] != width for row in rows):
            raise ValueError('Unexpected factual slot or measured BPE width')
        entries[width].append((group, rows))
    result = {}
    for width, pairs in entries.items():
        rows = [row for _, answers in pairs for row in answers]
        successes = {group: int(all(row['score']['full_answer_correct'] for row in answers))
                     for group, answers in pairs}
        expected = {row['answer'] for row in rows}
        attributes = Counter()
        errors = []
        for row in rows:
            if row['score']['full_answer_correct']:
                continue
            attribution = row['attribution']
            for key, value in attribution.items():
                if value is True:
                    attributes[key] += 1
            errors.append({'case_id': row['case_id'], 'reference': row['answer'], 'generated': row['text'],
                           'attribution': attribution, 'operational_inventory_hit': row['inventory_hit_legacy_leading']})
        result[str(width)] = {'groups': len(pairs), 'rows': len(rows), 'both_full': sum(successes.values()),
            'full_answer': len(rows) - len(errors), 'outcome_by_group': successes, 'lexical_types': len(expected),
            'errors_by_attribute': dict(attributes), 'incorrect_generation': errors}
    return result


def main(args):
    config, frozen, _ = load_freeze(args.freeze)
    seal = ref(args.freeze)
    holdout = ref(args.holdout)
    observed = read(checked_ref(holdout))
    if observed['status'] != 'PASS' or observed['freeze'] != seal:
        raise ValueError('This diagnostic requires the completed locked holdout and its immutable freeze')
    lock = read(checked_ref(observed['lock']))
    pack = lock['holdout_panel']
    if pack != frozen['suites']['holdout']:
        raise ValueError('The held input scope differs from the lock')
    data = read(checked_ref(pack['cases_file']))['metadata']
    wanted = {group: row['value_width'] for group, row in data.items()
              if row['language'] == 'ru' and row['value_novel'] and not row['composite_values']}
    strata = Counter(wanted.values())
    if strata != {1: 16, 2: 16, 3: 16, 4: 16}:
        raise ValueError('Expected the pre-frozen balanced Russian novel-simple stratum')
    sections = {name: _scan(result['grounding']['records'], wanted) for name, result in observed['subjects'].items()}
    contrasts = {}
    for seed in config['training']['seeds']:
        arms = {arm: sections[f'{arm}-{seed}'] for arm in 'ABCD'}
        cells = {}
        for baseline, trial in ('AB', 'CD', 'BD'):
            cells[f'{trial}_minus_{baseline}'] = {str(width): paired_binary(
                arms[baseline][str(width)]['outcome_by_group'], arms[trial][str(width)]['outcome_by_group'])
                for width in strata}
        contrasts[str(seed)] = cells
    write_new(fresh(args.output), {'kind': 'alice.m697.russian-novel-bpe-slices.v1', 'status': 'PASS',
        'freeze': seal, 'holdout': holdout, 'independent_groups_by_width': dict(strata), 'subjects': sections,
        'paired_by_seed': contrasts, 'scope': 'Exploratory fixed-width summaries of existing generations on held '
                    'four-record groups. The same lexical types recur across contexts. No criterion is updated.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'holdout', 'output'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    main(parser.parse_args())
