"""Select KL strength and the common-budget finalist from the frozen dev only."""

import argparse
import json
from pathlib import Path

from scripts.m695_evaluate import compare_readouts
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m695_protocol import fresh_path, load_freeze


def result(path, freeze):
    receipt = read(checked_ref(ref(path)))
    if receipt['status'] != 'PASS' or receipt['freeze'] != freeze:
        raise ValueError('Selection requires completed measurements on this exact freeze')
    return receipt


def last(arm):
    return read(checked_ref(arm['readouts'][-1]['result']))


def timeline(path, freeze):
    summary = result(path, freeze)
    return (read(checked_ref(summary['subjects']['source']['readout'])),
            read(checked_ref(summary['subjects']['1024']['readout'])), summary['subjects']['1024']['inventory'])


def paired_schedule(arms):
    journal = [list(map(json.loads, checked_ref(arm['generator']).read_text().splitlines())) for arm in arms]
    keys = ('step', 'groups', 'grounding_suite_sha256', 'grounding_packet_sha256', 'grounding_supervised_targets')
    compare_natural = all('natural' in series[0] for series in journal)
    for rows in zip(*journal, strict=True):
        expected = tuple(rows[0][k] for k in keys)
        for arm in rows[1:]:
            if tuple(arm[k] for k in keys) != expected:
                raise ValueError('Paired comparison changed a grounding ID, target, ordering or mask')
        natural = [arm['natural'] for arm in rows if 'natural' in arm]
        if any(row != natural[0] for row in natural[1:]):
            raise ValueError('KL and Diverse Replay must use the same independent natural packets')
    return {'updates': len(journal[0]), 'grounding_targets': sum(row['grounding_supervised_targets'] for row in journal[0]),
            'matched_grounding': True, 'compared_natural_inputs_for_all_arms': compare_natural,
            'compared_natural_inputs_where_present': any('natural' in rows[0] for rows in journal)}


def retention(pre, post, key):
    return max(post[panel][key] - pre[panel][key] for panel in ('archived', 'independent'))


def choose_kl(args, config, frozen):
    source, _, _ = timeline(args.timeline, frozen)
    source_lang = {'archived': source['language'], 'independent': source['language']['independent']}
    train = config['training']
    previews = []
    runs = [result(path, frozen) for path in args.trials]
    if {row['kl_weight'] for row in runs} != set(train['kl_weights']) or len(runs) != len(train['kl_weights']):
        raise ValueError('Evaluate each prescribed KL weight exactly once on common dev')
    matched = paired_schedule(runs)
    for path, run in zip(args.trials, runs, strict=True):
        if (run['arm'], run['phase'], run['seed'], run['steps']) != ('C', 'tune', train['seed'], train['kl_tune_updates']):
            raise ValueError('KL trials differ in source or budget')
        panel = last(run)
        language = {'archived': panel['language'], 'independent': panel['language']['independent']}
        previews.append({'weight': run['kl_weight'], 'receipt': ref(path),
                         'both_full_groups': panel['grounding']['rates']['key_swap/both_full']['count'],
                         'max_narrative_ce_delta': retention(source_lang, language, 'narrative_ce'),
                         'max_macro_ce_delta': retention(source_lang, language, 'macro_ce')})
    best = max(x['both_full_groups'] for x in previews)
    winning = min((x for x in previews if x['both_full_groups'] >= best - 4), key=lambda x: (
        x['max_narrative_ce_delta'], x['max_macro_ce_delta'], x['weight']))
    return {'kind': 'alice.m695.kl-weight-selection.v1', 'status': 'PASS', 'freeze': frozen, 'timeline': ref(args.timeline),
            'trials': previews, 'weight': winning['weight'], 'winning_trial': winning['receipt'], 'schedule': matched}


def violations(gates):
    failed = [gate for gate in gates.values() if gate['status'] == 'FAIL']
    score = sum(abs(gate['value'] - gate['limit']) / (abs(gate['limit']) or 1) for gate in failed)
    return len(failed), score


def choose_candidate(args, config, frozen):
    source, historical, history_inventory = timeline(args.timeline, frozen)
    paths = dict(zip('ABC', (args.a, args.b, args.c), strict=True))
    arms = {name: result(path, frozen) for name, path in paths.items()}
    cfg = config['training']
    if any((row['arm'], row['phase'], row['seed'], row['steps'], row['source']) != (
            name, 'main', cfg['seed'], cfg['updates'], config['source']) for name, row in arms.items()):
        raise ValueError('Expected all three arms with one initial checkpoint and common 512 steps')
    matched = paired_schedule(tuple(arms.values()))
    compared = compare_readouts(config, {'source': source, 'historical_B': historical,
                                         **{name: last(run) for name, run in arms.items()}})
    ranking = {}
    for name in arms:
        record = compared[name]
        failed, amount = violations(record['gates'])
        narrative = max(record['goals'][f'{panel}/narrative_ce']['value'] for panel in ('archived', 'independent'))
        ranking[name] = (record['promotion_gate'] != 'PASS', failed, amount, narrative, name)
    winner = min(arms, key=ranking.__getitem__)
    subjects = {'source': config['source'], 'historical_B': config['historical_B'],
                **{name: arm['endpoint'] for name, arm in arms.items()}}
    inventories = {'historical_B': history_inventory, **{name: arm['train_inventory'] for name, arm in arms.items()}}
    if args.repeat:
        repeated = result(args.repeat, frozen)
        if (repeated['arm'], repeated['phase'], repeated['seed'], repeated['steps'], repeated['kl_weight']) != (
                winner, 'repeat', cfg['repeat_seed'], cfg['updates'], arms[winner]['kl_weight']):
            raise ValueError('Holdout must retain the selected finalist and a second seed with the same settings')
        subjects['repeat'] = repeated['endpoint']
        inventories['repeat'] = repeated['train_inventory']
        paths['repeat'] = args.repeat
    return {'kind': 'alice.m695.dev-finalist-selection.v1', 'status': 'PASS', 'freeze': frozen, 'candidate': winner,
            'dev_promotion_qualified': compared[winner]['promotion_gate'] == 'PASS', 'promotion_requires_repeat': True,
            'subjects': subjects, 'inventories': inventories, 'training_receipts': {name: ref(path) for name, path in paths.items()},
            'timeline': ref(args.timeline), 'ranking': ranking, 'matched': matched, 'dev_comparisons': compared}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    kl = commands.add_parser('kl')
    kl.add_argument('--trials', type=Path, nargs=2, required=True)
    arms = commands.add_parser('candidate')
    for name in ('a', 'b', 'c', 'repeat'):
        arms.add_argument(f'--{name}', type=Path, required=name != 'repeat')
    for command in (kl, arms):
        for name in ('freeze', 'timeline', 'output'):
            command.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    config, _ = load_freeze(args.freeze)
    writer = choose_kl if args.operation == 'kl' else choose_candidate
    chosen = writer(args, config, ref(args.freeze))
    write_new(fresh_path(args.output), chosen)
    print(json.dumps({key: chosen[key] for key in ('weight', 'candidate', 'dev_promotion_qualified') if key in chosen}), flush=True)
