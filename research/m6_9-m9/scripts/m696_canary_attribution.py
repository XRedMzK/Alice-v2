"""Pair prior-value reproduction under exposure and the matched synthetic control."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from scripts.m696_statistics import paired_binary
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m696_protocol import fresh, load_freeze
from training.m69_grounding import _words


def main(args):
    from alice.native.tokenizer import NativeTokenizer
    from training.m696_data import canary_metadata

    config, freeze, _ = load_freeze(args.freeze)
    probe = read(checked_ref(ref(args.probe)))
    if (probe['status'] != 'PASS' or probe['freeze'] != ref(args.freeze)
            or probe['canary_audit'] != freeze['canary_audit']):
        raise ValueError('Expected the completed, matched synthetic exposure probe')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    metadata = canary_metadata(tokenizer, config['canary']['seed'])
    views = ('canary_swap', 'canary_replaced', 'canary_absent', 'control_unseen')
    by_arm = {}
    for arm in ('exposed', 'control'):
        rows = [json.loads(line) for line in checked_ref(probe['subjects'][arm]['answers']).read_text().splitlines()]
        by_view = defaultdict(dict)
        for row in rows:
            view = row['view']
            if view not in views:
                continue
            item = metadata[row['group_id']]
            value = _words(item['exposed_value'])
            visible = value in {_words(other) for _, other in row['facts']}
            if visible != (view == 'canary_swap'):
                raise ValueError('Former exposed value has an unexpected context status')
            by_view[view][row['case_id']] = {'family': item['family'], 'visible': visible,
                                            'stale_exact': _words(row['text']) == value,
                                            'correct_current': row['score']['full_answer_correct']}
        by_arm[arm] = by_view
    result = {}
    for view in views:
        before, after = (by_arm[name][view] for name in ('control', 'exposed'))
        if before.keys() != after.keys():
            raise ValueError('Exposure and control must share every test question')
        families = {}
        for name, rows in (('control', before), ('exposed', after)):
            scores = defaultdict(bool)
            for item in rows.values():
                scores[item['family']] |= item['stale_exact']
            families[name] = scores
        result[view] = {'cases': len(before), 'former_value_visible': view == 'canary_swap',
                        'predictions': {label: {'stale': sum(r['stale_exact'] for r in rows.values()),
                                                'correct_current': sum(r['correct_current'] for r in rows.values())}
                                        for label, rows in (('control', before), ('exposed', after))},
                        'paired_family_test': paired_binary(families['control'], families['exposed'])}
    write_new(fresh(args.output), {'kind': 'alice.m696.canary-conditional-reproduction.v1',
                                   'probe': ref(args.probe), 'freeze': ref(args.freeze), 'views': result,
                                   'promotion_gate_unchanged': probe['memorization_gate'],
                                   'definitions': 'Stale visible canary under value swap measures exposure-dependent binding errors. Exact stale codes under absent or independently replaced facts measure off-context reproduction.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'probe', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    main(parser.parse_args())
