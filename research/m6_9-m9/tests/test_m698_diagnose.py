from collections import Counter
from dataclasses import asdict

import pytest

from scripts.m696_diagnose import attribute, legacy_score
from scripts.m698_diagnose import count_normalized, exact_scoring, intervention_cases, render
from training.m697_data import _case
from training.m69_grounding import _words


def example():
    return _case('holdout', 'unit', 'en', False, (('Sera', 'strap'), ('Sara', 'brick')),
                 'Sera', 0, 'base', 0, 0)


def test_archived_scorer_keeps_longest_unsupported_prefix():
    case = example()
    known = {_words(value) for value in ('stone', 'strap', 'brick')}
    output = 'stone: answer'
    row = {**asdict(case), 'text': output, 'score': legacy_score(case, output),
           'attribution': attribute(case, output, known, owned=known), 'inventory_hit_legacy_leading': True}
    assert exact_scoring(row, case, known) == ('stone',)
    with pytest.raises(ValueError, match='scoring or fixture'):
        exact_scoring(dict(row, inventory_hit_legacy_leading=False), case, known)


def test_counterfactuals_keep_renderer_and_use_exact_different_bpe_lengths():
    case = example()
    sizes = {'strap': (1, 2), 'stone': (1, 2), 'rope': (12, 20), 'chain': (12, 20, 99), 'brick': (4,)}
    edits = intervention_cases(case, list(sizes), sizes.__getitem__, {'visible_prompt_rows': Counter()}, ('stone',))
    assert render(case) == case
    assert edits['target_same_bpe'].answer == 'rope'
    assert edits['target_different_bpe'].answer == 'chain'
    assert edits['key_swap_1'].answer == 'brick'
    assert edits['value_swap_1'].answer == 'brick'
    assert edits['reverse_record_order'].position == 1
    assert edits['remove_neighbor_1'].facts == (('Sera', 'strap'),)


def test_occurrence_count_preserves_repeat_and_word_boundaries():
    requested = {1: {('stone',)}, 2: {('red', 'stone')}}
    assert Counter(count_normalized('Red stone, red stone and stonework.', requested)) == {
        ('stone',): 2, ('red', 'stone'): 2}
