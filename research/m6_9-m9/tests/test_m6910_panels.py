from collections import Counter, defaultdict

import pytest

from alice.native.tokenizer import NativeTokenizer
from training import m6910_panels as panels
from training.m6910_copy import extract, prepare_prompt, supervision


@pytest.fixture(scope='module')
def frozen():
    tokenizer = NativeTokenizer('models/m3_tokenizer/tokenizer.json')
    rows = panels.make_panels(tokenizer)
    return tokenizer, rows, panels.audit_panels(rows, tokenizer)


def test_qualified_panel_scope_and_no_unplanned_overlap(frozen):
    _, rows, audit = frozen
    assert {name: data['groups'] for name, data in audit['summaries'].items()} == panels.SIZES
    assert len(rows['train']) >= 4096
    assert max(item.token_count for cohort in rows.values() for item in cohort) <= 240
    assert {item.record_count for item in rows['stress']} == {8, 16, 24, 32}
    assert {item.language for item in rows['stress']} == {'ru', 'en'}
    for item in rows['stress']:
        if item.status == 'absent':
            assert any(len(key) == len(item.query_key) and sum(a != b for a, b in zip(key, item.query_key)) == 1
                       for key, _ in item.records)
    overlap = audit['cross_split_overlap']
    assert all(data['bindings'] == data['prompts'] == data['unintended_key_overlap'] == data['values'] == 0
               for data in overlap.values())
    assert overlap['train/final']['planned_rebinding_key_overlap'] > 0
    assert overlap['train/final']['planned_head_familiar_values'] > 0
    assert not audit['historical_holdout_fixture_read']
    assert audit['lexical_capacity']['ru/1']['available_outside_old_dev_holdout_and_synthetic'] == 0


def test_query_pairs_novel_formats_and_duplicates(frozen):
    _, rows, _ = frozen
    train_families = {item.format_family for item in rows['train']}
    for name in ('dev', 'final'):
        matching = defaultdict(dict)
        seen = Counter()
        for item in rows[name]:
            matching[item.group_id][item.view] = item
            seen[item.view] += 1
            if item.format_class == 'novel_format':
                assert item.format_family not in train_families
            if item.view == 'duplicate_same':
                assert item.status == 'value' and len(item.spans) == 2
            if item.view == 'duplicate_conflict':
                assert item.status == 'ambiguous' and not item.spans
            if item.view == 'malformed':
                assert item.status == 'unsupported' and item.format_class == 'malformed'
            if item.view == 'familiar_value':
                assert item.language == 'ru' and item.value_bpe == 1 and item.head_train_value_seen
        assert all(seen[name] > 0 for name in ('swap', 'reorder', 'rebind', 'familiar_value', 'malformed',
                                             'duplicate_same', 'duplicate_conflict'))
        seen_sizes = Counter()
        for group in matching.values():
            first, second = group['query0'], group['query1']
            seen_sizes[first.record_count] += 1
            assert first.prompt.rsplit('\n', 1)[0] == second.prompt.rsplit('\n', 1)[0]
            assert first.query_key != second.query_key and first.value != second.value
            if 'swap' in group:
                assert group['swap'].value == second.value
            if 'reorder' in group:
                assert group['reorder'].value == first.value and group['reorder'].records == first.records[::-1]
        assert set(seen_sizes) == {2, 3, 4} and len(set(seen_sizes.values())) == 1


def test_byte_labels_independent_of_pointer_candidates_and_parser(frozen):
    tokenizer, rows, _ = frozen
    unicode = next(item for item in rows['final'] if item.value_kind == 'unicode' and item.status == 'value')
    duplicate = next(item for item in rows['final'] if item.view == 'duplicate_same' and item.format_family == 'table')
    natural = next(item for item in rows['final'] if item.format_family == 'passage' and item.status == 'value')
    for item in (unicode, duplicate, natural):
        prepared = prepare_prompt(item.prompt, tokenizer, max_span_words=8)
        assert len(prepared.ids) == item.token_count
        targets = supervision(prepared, item.status, item.spans)
        assert len(targets) == len(item.spans)
        assert all(prepared.copy(i) == item.value for i in targets)
    assert extract(duplicate.prompt).text == duplicate.value
    assert extract(natural.prompt).status == 'unsupported'
