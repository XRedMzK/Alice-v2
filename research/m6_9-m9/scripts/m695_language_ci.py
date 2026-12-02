"""Postprocess sealed M6.9.5 CE deltas with a paired source-cluster bootstrap."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from scripts.m695_evaluate import _open_lock
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m695_protocol import fresh_path, load_freeze


DOMAINS = ('ru', 'en', 'code')
METRICS = ('macro_ce', 'narrative_ce', *DOMAINS)
IDENTITY = ('case_id', 'source', 'domain', 'category', 'text', 'tokens')


def checked_records(subject):
    pin = subject['language']['independent']['records']
    with checked_ref(pin).open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != subject['language']['independent']['documents']
            or len({row['case_id'] for row in rows}) != len(rows)
            or any(not math.isfinite(row['ce']) or row['tokens'] <= 0
                   or not math.isclose(row['ce'], row['nll_sum'] / row['tokens'], rel_tol=2e-6) for row in rows)):
        raise ValueError('Independent language CE records are incomplete or malformed')
    return {row['case_id']: row for row in rows}


def source_strata(rows):
    strata = defaultdict(lambda: defaultdict(list))
    owners = {}
    for case_id, row in sorted(rows.items()):
        stratum = (row['domain'], row['category'])
        if owners.setdefault(row['source'], stratum) != stratum:
            raise ValueError('A language source cluster cannot be resampled across distinct strata')
        strata[stratum][row['source']].append(case_id)
    wanted = {('ru', 'ordinary'), ('en', 'ordinary'), ('code', 'code'),
              ('ru', 'narrative'), ('en', 'narrative')}
    if set(strata) != wanted or any(len(groups) < 2 for groups in strata.values()):
        raise ValueError('Expected each known language stratum to have multiple independent sources')
    return {stratum: tuple(sorted(groups.items())) for stratum, groups in sorted(strata.items())}


def _weighted_strata(samples, doc_counts, predicate):
    relevant = [(key, count) for key, count in doc_counts.items() if predicate(key)]
    return sum(samples[key] * count for key, count in relevant) / sum(count for _, count in relevant)


def _reduce(samples, doc_counts):
    domains = {domain: _weighted_strata(samples, doc_counts, lambda key: key[0] == domain) for domain in DOMAINS}
    return {'macro_ce': sum(domains.values()) / len(domains),
            'narrative_ce': _weighted_strata(samples, doc_counts, lambda key: key[1] == 'narrative'), **domains}


def paired_language(before, after, strata, draws):
    if before.keys() != after.keys() or any(any(before[key][field] != after[key][field] for field in IDENTITY)
                                            for key in before):
        raise ValueError('Compared language cases differ in identity, text or token coverage')
    delta = {key: after[key]['ce'] - row['ce'] for key, row in before.items()}
    estimates, counts, samples = {}, {}, {}
    for stratum, groups in strata.items():
        sums = np.asarray([sum(delta[key] for key in keys) for _, keys in groups])
        sizes = np.asarray([len(keys) for _, keys in groups])
        estimates[stratum], counts[stratum] = sums.sum() / sizes.sum(), int(sizes.sum())
        indices = draws[stratum]
        samples[stratum] = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    values, replicates = _reduce(estimates, counts), _reduce(samples, counts)
    return {metric: {'delta_nats': float(values[metric]),
                     'percentile_95ci': np.quantile(replicates[metric], (.025, .975)).tolist()} for metric in METRICS}


def ci_report(args):
    held_pin = ref(args.holdout)
    held = read(checked_ref(held_pin))
    if held.get('kind') != 'alice.m695.holdout-comparison.v1' or held.get('status') != 'PASS':
        raise ValueError('Run only after the complete locked holdout evaluation is recorded')
    config, _ = load_freeze(checked_ref(held['freeze']))
    lock_pin, lock = _open_lock(checked_ref(held['lock']), config, held['freeze'])
    subjects = held['subjects']
    if subjects.keys() != lock['subjects'].keys() or any(subjects[name]['checkpoint'] != pin for name, pin in lock['subjects'].items()):
        raise ValueError('Language readouts do not match the sealed endpoints')
    data = {name: checked_records(subject) for name, subject in subjects.items()}
    strata = source_strata(data['source'])
    rng = np.random.default_rng(args.seed)
    draws = {stratum: rng.integers(len(groups), size=(args.replicates, len(groups))) for stratum, groups in strata.items()}
    pairs = [('source', name) for name in data if name != 'source']
    pairs.extend(('historical_B', name) for name in data if name not in ('source', 'historical_B'))
    pairs.extend((('A', 'B'), ('A', 'C'), ('B', 'C')))
    if 'repeat' in data:
        pairs.append((lock['candidate'], 'repeat'))
    deltas = {}
    for before, after in pairs:
        effects = paired_language(data[before], data[after], strata, draws)
        for metric in METRICS:
            field = metric if metric in ('macro_ce', 'narrative_ce') else ('by_domain', metric)

            def point(subject):
                recorded = subjects[subject]['language']['independent']
                return recorded[field] if isinstance(field, str) else recorded[field[0]][field[1]]

            if not math.isclose(effects[metric]['delta_nats'], point(after) - point(before), abs_tol=1e-9):
                raise ValueError('Source-cluster point estimate disagrees with the frozen metric')
        deltas[f'{after}_minus_{before}'] = effects
    write_new(fresh_path(args.output), {
        'kind': 'alice.m695.source-cluster-language-ci.v1', 'holdout': held_pin, 'lock': lock_pin,
        'implementation': ref(Path(__file__)), 'replicates': args.replicates, 'seed': args.seed,
        'source_clusters': sum(len(groups) for groups in strata.values()),
        'strata': {f'{domain}/{category}': {'sources': len(groups), 'documents': sum(len(keys) for _, keys in groups)}
                   for (domain, category), groups in strata.items()}, 'deltas': deltas,
        'interpretation': 'Exploratory paired source-cluster percentile intervals with fixed document stratum weights. '
                          'The decision retains its frozen point estimates. The source counts per stratum are small.',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holdout', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--replicates', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=695051)
    params = parser.parse_args()
    if params.replicates < 100 or params.seed < 0:
        parser.error('Use a nonnegative bootstrap seed and at least 100 replicates')
    ci_report(params)
