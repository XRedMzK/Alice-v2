from dataclasses import asdict

from scripts.m697_diagnose import edit_distance, known_prefix, prefix_length, synthetic_controls
from training.m691_data import BindingCase
from training.m69_grounding import _words


def test_known_prefix_prefers_the_complete_visible_value():
    row = {'text': 'white tea.', 'facts': [('Pearl', 'white tea'), ('Rose', 'iced coffee')],
           'distractor_value': 'hot milk'}
    known = {_words(value) for value in ('white', 'white tea pot', 'white tea pot extra', 'iced', 'hot')}
    assert known_prefix(row, known) == ()
    assert known_prefix({**row, 'text': 'white tea pot with flowers'}, known) == ('white', 'tea', 'pot')
    assert known_prefix({**row, 'text': 'hot milk.'}, known) == ()


def test_taxonomy_has_known_unknown_neighbor_and_composition_controls_in_both_languages():
    examples = {}
    for lang in ('ru', 'en'):
        case = BindingCase(f'control-{lang}', 'group', 'holdout', lang, 'retrieval', 'shared_name',
                           'A', (('A', 'expected'), ('B', 'neighbor')), None, 'prompt', 'expected',
                           'base', 0, 0, 0, 'context', None)
        for composite in (False, True):
            examples[lang, composite] = asdict(case)
    controls = synthetic_controls(examples)
    assert len(controls) == 26
    for lang in ('ru', 'en'):
        assert any(row['language'] == lang and row['attribution']['cross_record_feature_composition'] for row in controls)
        for kind in ('simple', 'composite'):
            group = [row for row in controls if (row['language'], row['value_kind']) == (lang, kind)]
            assert any(row['exact_unsupported_inventory'] for row in group)
            assert any(row['legacy_leading'] and not row['exact_unsupported_inventory'] for row in group)
            assert any(row['attribution']['wrong_neighbor'] for row in group)
            assert any(row['attribution']['unknown_hallucination'] for row in group)


def test_similarity_works_for_characters_and_bpe_ids():
    assert edit_distance('Мария', 'Марий') == 1
    assert prefix_length('Мария', 'Марий') == 4
    assert edit_distance((15, 2, 3), (15, 8, 3)) == 1
    assert prefix_length((15, 2, 3), (15, 8, 3)) == 1
