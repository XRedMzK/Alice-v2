from collections import defaultdict
from itertools import islice
from pathlib import Path

import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m68_data import encode_document
from training.m691_protocol import read
from training.m696_data import _near
from training.m698_data import paired_packets as historical_packets
from training.m698_protocol import load_freeze
from training.m699_data import BindingFocusedStream, D1_SELECTION, _protected_bindings, paired_packets


@pytest.fixture(scope='module')
def archived():
    config, frozen, legacy, _ = load_freeze(Path('experiments/m6_9_8/freeze-v1.json'))
    return NativeTokenizer(config['tokenizer']['path']), frozen, legacy


@pytest.mark.parametrize('seed', (69411, 69423, 69637))
def test_d2_changes_queries_and_binding_without_changing_facts_or_targets(archived, seed):
    tokenizer, _, _ = archived
    inventory = read(D1_SELECTION)['endpoints'][f'D1-{seed}']['inventory']
    trial = BindingFocusedStream(tokenizer, seed, archive_bindings=_protected_bindings(inventory))
    before, absent = defaultdict(int), defaultdict(int)
    for index, (_, d1, _) in enumerate(historical_packets(tokenizer, seed, 28)):
        d2 = trial.remap(index, d1)
        for left, right in zip(d1, d2, strict=True):
            assert (left.case_id, left.group_id, left.position, left.view, left.category, left.key_kind) == (
                right.case_id, right.group_id, right.position, right.view, right.category, right.key_kind)
            assert tuple(value for _, value in left.facts) == tuple(value for _, value in right.facts)
            assert left.value == right.value and left.answer == right.answer
            old, new = (encode_document(tokenizer, case.messages) for case in (left, right))
            assert old['supervised_targets'] == new['supervised_targets']
            assert old['labels'][old['labels'] != -100].tolist() == new['labels'][new['labels'] != -100].tolist()
            if right.view == 'absent':
                assert right.query_key not in dict(right.facts)
                before[left.language] += any(_near(left.query_key, key) for key, _ in left.facts)
                absent[right.language] += any(_near(right.query_key, key) for key, _ in right.facts)
    coverage = trial.coverage()
    for language in ('ru', 'en'):
        assert absent[language] >= 20 and absent[language] > before[language]
        key = f'familiar_rebinding_queries/{language}/'
        assert sum(value for label, value in coverage['D2'].items() if label.startswith(key)) > 0
        for width in (2, 3, 4):
            prefix = f'{language}/{width}'
            assert coverage['D1'][f'direct_queries/{prefix}'] == coverage['D2'][f'direct_queries/{prefix}']
            assert coverage['D2'][f'queries_with_near_neighbor/{prefix}'] >= coverage['D1'][f'queries_with_near_neighbor/{prefix}']
            assert coverage['D2'][f'query_only_minimal_pairs/{prefix}'] >= coverage['D1'][f'query_only_minimal_pairs/{prefix}']
    assert coverage['D1']['unique_bindings'] == coverage['D2']['unique_bindings']
    with pytest.raises(ValueError, match='successive'):
        trial.remap(0, d1)


def test_packet_receipts_reproduce_exact_archived_d1_source(archived):
    tokenizer, frozen, legacy = archived
    seed = 69423
    key = str(seed)
    args = legacy, tokenizer, seed, frozen['baseline'][key]['grounding'], frozen['d1_schedules'][key]['records']
    first = list(islice(paired_packets(*args), 4))
    second = list(islice(paired_packets(*args), 4))
    assert [item[0] for item in first] == [item[0] for item in second]
    assert [item[1] for item in first] == [item[1] for item in second]
    assert all(record['changed_rows'] > 0 and record['d1_batch_sha256'] != record['d2_batch_sha256']
               for record, _, _ in first)
