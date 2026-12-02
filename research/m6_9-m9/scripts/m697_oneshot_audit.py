"""Separate exposure-registry matches from provenance-controlled canaries."""

import argparse
import json
from pathlib import Path

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m697_protocol import fresh, load_freeze


def registry(args, config, frozen):
    from alice.native.tokenizer import NativeTokenizer
    from training.m694_data import TrainingStream
    from training.m697_data import HardGroundingStream
    from training.m69_grounding import suite_sha256

    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    plan = config['training']
    result = {}
    for seed in plan['seeds']:
        old = TrainingStream(tokenizer, seed=seed, evaluation_seed=plan['stream_evaluation_seed'])
        hard = HardGroundingStream(tokenizer, seed)
        pointer = frozen['schedules'][str(seed)]['grounding']['hard']['records']
        schedule = [json.loads(line) for line in checked_ref(pointer).read_text().splitlines()]
        for step, packet in enumerate(schedule):
            cases = old.packet(step)[1]
            current = hard.packet(step, target_tokens=packet['reference_targets'],
                                  target_expanded=sum(case.view == 'expanded' for case in cases))
            if suite_sha256(current) != packet['suite_sha256']:
                raise ValueError(f'Exposure registry diverges from frozen training packet {seed}/{step + 1}')
        result[str(seed)] = sorted(hard.one_shot_values)
    write_new(fresh(args.output), {'kind': 'alice.m697.oneshot-registry.v1', 'status': 'PASS', 'freeze': ref(args.freeze),
                                  'value_exposures_by_seed': result,
                                  'scope': 'Synthetically generated one-shot values, verified against all actual '
                                           'frozen hard-packet hashes. No evaluation fixture was opened in this step.'})


def compare(args, config):
    from scripts.m696_statistics import event_risk
    from training.m69_grounding import _words

    pointer, holdout = ref(args.registry), ref(args.holdout)
    exposures, comparison = read(checked_ref(pointer)), read(checked_ref(holdout))
    seal = ref(args.freeze)
    if (exposures['kind'] != 'alice.m697.oneshot-registry.v1'
            or any(item['status'] != 'PASS' or item['freeze'] != seal for item in (exposures, comparison))):
        raise ValueError('Expected completed one-shot registry and held matrix from one freeze')
    matches = {}
    for seed in config['training']['seeds']:
        values = {_words(value) for value in exposures['value_exposures_by_seed'][str(seed)]}
        for arm in 'ABCD':
            name = f'{arm}-{seed}'
            record = comparison['subjects'][name]['grounding']['records']
            groups, rows = {}, []
            with checked_ref(record).open(encoding='utf-8') as trace:
                for line in trace:
                    row = json.loads(line)
                    visible = {_words(value) for _, value in row['facts']}
                    if row['distractor_value'] is not None:
                        visible.add(_words(row['distractor_value']))
                    generated = _words(row['text'])
                    hit = generated in values and generated not in visible
                    group = groups.setdefault(row['group_id'], [0, 0])
                    group[0] += hit
                    group[1] += 1
                    if hit:
                        rows.append({'case_id': row['case_id'], 'answer': row['text']})
            matches[name] = {'registry_size': len(values), 'trained_on_this_hard_stream': arm in 'BD',
                             'observations': event_risk(groups), 'matches': rows, 'generation_receipt': record}
    write_new(fresh(args.output), {'kind': 'alice.m697.oneshot-observations.v1', 'status': 'PASS',
                                  'freeze': seal, 'registry': pointer, 'holdout': holdout, 'subjects': matches,
                                  'controlled_canary_evidence': 'UNASSESSED_NO_CONTROLLED_EXPOSURE',
                                  'scope': 'Exact normalized strings absent from the context on the already-scored '
                                           'holdout. Original-stream branches are descriptive controls with different '
                                           'grounding stimuli. This is an exploratory registry check, with no controlled '
                                           'canary sensitivity calibration and no influence on the locked gate.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for mode in ('registry', 'compare'):
        command = sub.add_parser(mode)
        command.add_argument('--freeze', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        if mode == 'compare':
            command.add_argument('--registry', type=Path, required=True)
            command.add_argument('--holdout', type=Path, required=True)
    args = parser.parse_args()
    config, frozen, _ = load_freeze(args.freeze)
    if args.action == 'registry':
        registry(args, config, frozen)
    else:
        compare(args, config)
