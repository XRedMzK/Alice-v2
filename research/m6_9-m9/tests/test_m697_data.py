"""Actual-tokenizer regressions for hard grounding generation and isolation."""

from collections import Counter, defaultdict
from pathlib import Path

import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m68_data import encode_document
from training.m694_data import TrainingStream
from training.m696_data import _near
from training.m697_data import TRAINING_SEEDS, HardGroundingStream, audit, build_panel
from training.m69_grounding import _EXPANDED_END, _MISSING


@pytest.fixture(scope='module')
def tokenizer():
    path = Path(__file__).resolve().parents[1] / 'models/m3_tokenizer/tokenizer.json'
    if not path.is_file():
        pytest.skip('Frozen project tokenizer fixture unavailable')
    return NativeTokenizer(path)


def test_hard_packets_match_supervised_bpe_and_are_fresh(tokenizer):
    source = TrainingStream(tokenizer, TRAINING_SEEDS[0])
    hard = HardGroundingStream(tokenizer, TRAINING_SEEDS[0])
    repeated = HardGroundingStream(tokenizer, TRAINING_SEEDS[0])
    seen = set()
    similarities = Counter()
    for step in range(32):
        baseline = source.packet(step)[1]
        budget = sum(encode_document(tokenizer, case.messages)['supervised_targets'] for case in baseline)
        expanded = sum(case.view == 'expanded' for case in baseline)
        rows = hard.packet(step, target_tokens=budget, target_expanded=expanded)
        assert rows == repeated.packet(step, target_tokens=budget, target_expanded=expanded)
        assert len(rows) == 14
        assert len({row.case_id for row in rows}) == 14
        assert sum(encode_document(tokenizer, row.messages)['supervised_targets'] for row in rows) == budget
        blocks = defaultdict(list)
        for row in rows:
            blocks[row.group_id].append(row)
            expected = dict(row.facts).get(row.query_key, _MISSING[row.language])
            if row.category == 'expanded':
                expected += _EXPANDED_END[row.language]
            assert row.answer == expected
        assert not seen.intersection(blocks)
        seen.update(blocks)
        assert sorted(len(rows[0].facts) for rows in blocks.values()) == [2, 3, 4]
        for group in blocks.values():
            base = [row for row in group if row.view == 'base']
            assert {row.query_key for row in base} == set(dict(base[0].facts))
            assert sorted(row.position for row in base) == list(range(len(base)))
            assert sum(len(tokenizer.encode_user_text(row.value)) == 1 for row in base) == 1
            features = {row.key_slot: row.query_key for row in base}
            similarities[group[0].language, _near(features[0], features[1])] += 1
        assert {row.language for row in rows if row.view == 'absent'} == {'ru', 'en'}
    assert similarities['ru', True] == similarities['en', True]
    assert similarities['ru', False] == similarities['en', False]
    with pytest.raises(ValueError, match='successive'):
        hard.packet(0)


def test_distinct_diagnostic_foci_keep_identical_geometry(tokenizer):
    for focus, near, min_one in (('hard_key', True, 0), ('hard_value', False, 3)):
        stream = HardGroundingStream(tokenizer, TRAINING_SEEDS[0], focus=focus)
        rows = stream.packet(0, target_tokens=76, target_expanded=2)
        by_group = defaultdict(dict)
        assert len(rows) == 14
        assert sum(encode_document(tokenizer, row.messages)['supervised_targets'] for row in rows) == 76
        for row in rows:
            if row.view == 'base':
                by_group[row.group_id][row.key_slot] = row
        assert all(_near(group[0].query_key, group[1].query_key) == near for group in by_group.values())
        widths = [len(tokenizer.encode_user_text(row.value)) for group in by_group.values() for row in group.values()]
        assert widths.count(1) == min_one


def test_independent_panel_bins_and_pretrained_inventory(tokenizer):
    audited = audit(tokenizer)
    for split, size in (('dev', 256), ('holdout', 512)):
        cases, metadata = build_panel(split, tokenizer)
        assert len(metadata) == size
        wanted = sum(7 if split == 'holdout' else 3 + 2 * (item['canonical_records'] < 4
                     and item['diagnostic_subset'] != 'control') for item in metadata.values())
        assert len(cases) == wanted
        assert set(audited[split]['subgroups'].values()) == {size // 32}
        assert max(audited[split]['canonical_count'].values()) - min(audited[split]['canonical_count'].values()) <= 1
        assert not any(value for counts in audited[split]['overlap'].values() for value in counts.values())
        assert Counter(row.view for row in cases)['absent'] == size
        assert {row['diagnostic_subset'] for row in metadata.values()} == {'control', 'hard_key', 'hard_value', 'combined'}
        for name, row in metadata.items():
            target = [c for c in cases if c.group_id == name and c.view != 'absent']
            assert all(len(tokenizer.encode_user_text(case.answer)) == row['value_width'] for case in target)
            assert all((_near(pair[0].query_key, pair[1].query_key) == row['similar_keys'])
                       for pair in zip(target[::2], target[1::2], strict=True))
            assert all((count == 0 if row['value_novel'] else count > 0)
                       for pair in row['value_frequencies'].values() for count in pair)
            if row['diagnostic_subset'] != 'control':
                assert sum(case.view == '4_verified' for case in target) == 2
        assert sum(row['language'] == 'ru' and row['value_novel'] and row['value_width'] == 1
                   for row in metadata.values()) >= 8
    assert not any(audited['dev_holdout_overlap'].values())
    for record in audited['hard_streams'].values():
        assert record['unique_one_shot_values'] > 0
        assert record['budget_exact_steps'] == 1024
        assert record['supervised_targets'] == 82658
