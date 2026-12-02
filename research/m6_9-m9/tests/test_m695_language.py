import random

import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m68_evaluation import ref
from training.m695_language import (
    REPLAY_ROOT, ROOT, _fair_order, build_dialogue_cases, build_language_cases, build_replay_plan,
    score_dialogue,
)


def test_independent_panels_have_two_languages_code_and_disjoint_source_groups():
    tok = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    dev, test = [build_language_cases(tok, split) for split in ('dev', 'test')]
    assert len(dev) == len(test) == 25
    assert {case.source for case in dev}.isdisjoint(case.source for case in test)
    assert {case.text for case in dev}.isdisjoint(case.text for case in test)
    for cases in (dev, test):
        assert {(c.domain, c.category) for c in cases} == {
            ('ru', 'ordinary'), ('ru', 'narrative'), ('en', 'ordinary'), ('en', 'narrative'), ('code', 'code')}


def test_dialogue_scoring_requires_current_facts_and_preserves_actor_boundary():
    case = next(c for c in build_dialogue_cases('test') if c.category == 'multiturn' and c.language == 'en')
    assert score_dialogue(case, 'On the kitchen table.')['passed']
    assert not score_dialogue(case, 'By the back door, not the kitchen table.')['passed']
    assert not score_dialogue(case, 'On the kitchen table.\nUser: thank you.')['passed']
    arithmetic = next(c for c in build_dialogue_cases('test') if c.category == 'arithmetic' and c.language == 'en')
    assert score_dialogue(arithmetic, ' 11. ')['passed']
    assert not score_dialogue(arithmetic, '11 pencils.')['passed']


def test_fair_order_spreads_rare_strata_without_repetition():
    groups = {'small': [1, 2], 'large': list(range(3, 103))}
    order = _fair_order(groups, random.Random(6))
    assert set(order) == set(range(1, 103)) and len(order) == 102
    assert sum(item <= 2 for item in order[:50]) == 1
    assert order == _fair_order(groups, random.Random(6))


@pytest.mark.skipif(not (REPLAY_ROOT / 'manifest.json').is_file(), reason='Materialized local replay catalog required')
def test_replay_main_schedule_has_exact_prefix_and_distinct_sources():
    tokenizer = ref(ROOT / 'models/m3_tokenizer/tokenizer.json')
    short = build_replay_plan(tokenizer, 69511, 12)
    full = build_replay_plan(tokenizer, 69511, 512)

    def ids(packets):
        return [[[row[0] for row in group] for group in step] for step in packets]

    assert ids(short.packets) == ids(full.packets[:12])
    for source in ('clm', 'assistant'):
        assert full.audit[source]['unique_documents'] == 2048
        assert full.audit[source]['max_presentations'] == 1
    assert full.audit['assistant']['domains'] == {'ru': 1024, 'en': 1024}
    assert not any(full.audit['overlaps'].values())
