from pathlib import Path

from alice.native.tokenizer import NativeTokenizer
from scripts.m699_causal import hooks, related
from scripts.m699_diagnose import boundary, candidate_values, rankings, render, variants
from scripts.m699_exposure import phrases
from training.m52_generation import ByteLevelCodec
from training.m68_data import encode_document
from training.m698_panels import _case


FACTS = (('VM25A', 'клуб'), ('VM25B', 'стул'), ('NM62W', 'зонт'))


def fixture(key='VM25A'):
    return _case('dev', 'unit', 'ru', True, FACTS, key, 0, 'absent' if key == 'VM25C' else '4_verified')


def test_isolation_preserves_query_and_labels_only_visible_record():
    focal = fixture()
    assert render(focal, None) == focal
    variants_ = variants(focal, list, ['медь'])
    target, irrelevant, key_swap = (variants_[k] for k in ('target_isolation', 'irrelevant_isolation', 'query_swap'))
    assert target.query_key == irrelevant.query_key == focal.query_key
    assert target.facts == (FACTS[0],) and target.answer == 'клуб'
    assert irrelevant.facts == (FACTS[1],) and irrelevant.answer == 'Неизвестно.'
    assert key_swap.query_key == 'VM25B' and key_swap.answer == 'стул'
    assert variants_['value_swap'].answer == 'стул'
    assert variants_['reverse'].position == 2
    assert variants_['replace_irrelevant'].answer == focal.answer
    assert variants_['replace_target'].answer == 'медь'
    assert variants(fixture('VM25C'), list, ['медь'])['empty_context'].answer == 'Неизвестно.'


def test_ranking_excludes_external_candidates_and_retains_ties():
    case = fixture()
    alternatives = candidate_values(case, ('КЛУБ.', 'море'))
    assert alternatives == {'клуб': 'correct', 'стул': 'neighbor', 'зонт': 'neighbor',
                            'Неизвестно.': 'refusal', 'море': 'external-generated'}
    metric = ['first_token_logp', 'value_mean_logp', 'sequence_sum_logp', 'sequence_mean_logp']
    candidates = [{'value': value, 'role': role, **dict.fromkeys(metric, score)}
                  for (value, role), score in zip(alternatives.items(), (-1.0, -1.0, -3.0, -4.0, -.25), strict=True)]
    row = rankings(case, candidates)['first_token_logp']
    assert row == {'correct_strict_winner': False, 'nearest_competitor': 'стул', 'margin': 0,
                   'external_competitor': 'море', 'external_margin': -.75}


def test_prompt_spans_are_independently_retokenized_around_real_delimiters():
    tok = NativeTokenizer(Path('models/m3_tokenizer/tokenizer.json'))
    codec = ByteLevelCodec(tok.path)
    case = fixture()
    obs = boundary(case, encode_document(tok, case.messages), tok, codec)
    assert [row['value'] for row in obs] == [v for _, v in FACTS]
    assert [row['response_value_ids'] for row in obs] == [tok.encode_user_text(v) for _, v in FACTS]
    assert obs[1]['key_similarity']['character_edit_distance'] == 1
    assert obs[0]['prompt_value_ids'] == obs[0]['response_value_ids']
    assert obs[0]['byte_span'][1] - obs[0]['byte_span'][0] == len('клуб'.encode())


def test_natural_frequency_counts_whole_phrases_and_removes_role_markers():
    requested = {1: {('club',)}, 2: {('blue', 'bag')}}
    observed = phrases(b"CLUB, clubbing; blue bag. <|user|> blue baggage.", requested)
    assert dict(observed) == {('club',): 1, ('blue', 'bag'): 1}


def test_patches_removed_even_when_intervention_raises():
    import pytest
    from torch import nn

    site = nn.Identity()
    with pytest.raises(RuntimeError), hooks({'attnres': site}, lambda name: lambda *args: None):
        raise RuntimeError('check hook cleanup')
    assert len(site._forward_hooks) == 0
