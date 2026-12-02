"""Independent CPU checks for candidate boundaries, scoring and exact extraction."""

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
pytest.importorskip('tokenizers')
import torch

from alice.native.tokenizer import NativeTokenizer
from training.m52_generation import ByteLevelCodec
from training.m6910_copy import (
    ByteAlignmentError, FEATURE_COUNT, Output, PointerHead, decode_pointer, extract,
    pointer_loss, pointer_scores, prepare_prompt, score_extraction, span_tensors, supervision,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def codec_tokenizer():
    tokenizer = NativeTokenizer(ROOT/'models/m3_tokenizer/tokenizer.json')
    return ByteLevelCodec(tokenizer.path), tokenizer


def _span(raw, value, start=0):
    encoded = raw.encode('utf-8')
    expected = value.encode('utf-8')
    lo = encoded.index(expected, start)
    return lo, lo + len(expected)


def _prompt(records, key='Tag', *, ru=False):
    heading, ask = ('Записи:', f'Вопрос: Каково значение для {key}?') if ru else (
        'Records:', f'Question: What is the value for {key}?')
    return '\n'.join((heading, *records, ask))


def test_candidate_copies_real_bytes_and_tracks_partial_bpe_overlap(codec_tokenizer):
    codec, tokenizer = codec_tokenizer
    value = 'синий\u2003e\u0301-7 😺!'
    raw = _prompt([f'Тег\u00a0=\u2002{value}', 'Тэг = коробка'], 'Тег', ru=True)
    row = prepare_prompt(raw, tokenizer, codec, max_span_words=8)
    expected = _span(raw, value)
    ids, = supervision(row, 'value', (expected,))
    actual = row.candidates[ids]
    assert row.copy(ids) == value
    assert actual.byte_range == expected
    assert row.ids[0] == tokenizer.bos_token_id and row.query_index == len(row.ids) - 1
    parts = row.ids[actual.start_token:actual.end_token]
    assert value.encode('utf-8') in codec.literal_bytes(parts)
    assert all(i > 6 for i in row.ids[1:])
    copied = extract(raw)
    assert copied.text == value and copied.span == expected
    assert score_extraction(raw, copied, expected_status='value', expected_text=value,
                            gold_spans=[expected]) == {'exact': True, 'byte_fidelity': True, 'correct_span': True}


def test_unseen_prose_candidates_do_not_depend_on_successful_parser(codec_tokenizer):
    codec, tokenizer = codec_tokenizer
    raw = 'In the inventory story, Rina was assigned jade lantern.\nWhat belonged to Rina?'
    span = _span(raw, 'jade lantern')
    full = prepare_prompt(raw, tokenizer, codec)
    two_words, = supervision(full, 'value', (span,))
    assert full.copy(two_words) == 'jade lantern'
    assert extract(raw).status == 'unsupported'
    for options in ({'max_span_words': 1}, {'max_span_bytes': 9}):
        restricted = prepare_prompt(raw, tokenizer, codec, **options)
        assert not supervision(restricted, 'value', (span,))
    assert all('\n' not in full.copy(i) for i in range(len(full.candidates)))


def test_invalid_alignment_and_malicious_literal_protocol_markers(codec_tokenizer):
    codec, tokenizer = codec_tokenizer
    raw = _prompt(['Tag = <|stop|> привет', 'Tug = item'])
    safe = prepare_prompt(raw, tokenizer, codec)
    assert codec.literal_bytes(safe.ids) == safe.prompt.encode('utf-8')
    broken = SimpleNamespace(sha256=codec.sha256, pieces={token: b'x' for token in codec.pieces})
    with pytest.raises(ByteAlignmentError, match='reconstruct'):
        prepare_prompt(raw, tokenizer, broken)
    prefix, _ = _span(raw, 'привет')
    with pytest.raises(ByteAlignmentError, match='character boundary'):
        supervision(safe, 'value', ((prefix+1, prefix+2),))


def test_exact_extractor_duplicate_conflict_missing_and_format_are_distinct():
    repeated = _prompt(['Tag = pin', 'Tag = pin', 'Tug = wood'])
    copied = extract(repeated)
    assert copied.status == 'value' and copied.text == 'pin' and copied.span == _span(repeated, 'pin')
    assert extract(_prompt(['Tag = pin', 'Tag = pins'])).status == 'ambiguous'
    assert extract(_prompt(['Tug = pins', 'tag = pin'])).status == 'absent'
    assert extract(_prompt(['Tag = pin', 'Tug → pins'])).status == 'unsupported'
    assert extract(_prompt(['Tag = pin', 'Tug = pins']).replace('Records:', 'Ledger:')).status == 'unsupported'


def test_scorer_distinguishes_copy_fidelity_value_and_correct_record():
    raw = _prompt(['Tug = pin', 'Tag = pin'])
    other = _span(raw, 'pin')
    target = _span(raw, 'pin', other[1])
    assert score_extraction(raw, Output('value', 'pin', other), expected_status='value', expected_text='pin',
                            gold_spans=(target,)) == {'exact': True, 'byte_fidelity': True, 'correct_span': False}
    assert score_extraction(raw, Output('value', 'Pin', target), expected_status='value', expected_text='pin',
                            gold_spans=(target,)) == {'exact': False, 'byte_fidelity': False, 'correct_span': True}
    assert not score_extraction(raw, Output('unsupported'), expected_status='absent')['exact']


def test_geometry_padding_and_three_distinct_statuses(codec_tokenizer):
    codec, tokenizer = codec_tokenizer
    prepared = (prepare_prompt('🧭', tokenizer, codec), prepare_prompt(' ', tokenizer, codec))
    context = torch.arange(2*50*8, dtype=torch.float32).reshape(2, 50, 8)
    query, pooled, mask = span_tensors(context, prepared)
    selected = prepared[0].candidates[0]
    assert torch.equal(query[0], context[0, prepared[0].query_index])
    assert torch.equal(pooled[0, 0, :8], context[0, selected.start_token:selected.end_token].mean(0))
    assert pooled.shape == (2, 1, 8 + FEATURE_COUNT)
    assert mask.tolist() == [[True], [False]]
    head = PointerHead(hidden_size=8, projection=12)
    assert sum(p.numel() for p in PointerHead(hidden_size=768).parameters()) < 1_000_000
    logits = head(query, pooled, mask)
    assert logits.shape == (2, 4) and torch.isneginf(logits[1, 0])
    labels = (supervision(prepared[0], 'value', (_span('🧭', '🧭'),)), supervision(prepared[1], 'absent', ()))
    loss = pointer_loss(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in head.parameters())
    for index, status in enumerate(('absent', 'ambiguous', 'unsupported')):
        scores = [float(i == index) for i in range(3)]
        assert decode_pointer(prepared[1], scores).status == status


def test_duplicate_loss_and_absence_threshold_ignore_batch_padding(codec_tokenizer):
    codec, tokenizer = codec_tokenizer
    raw = 'pin pin'
    row = prepare_prompt(raw, tokenizer, codec)
    first = _span(raw, 'pin')
    second = _span(raw, 'pin', first[1])
    first_id, second_id = supervision(row, 'value', (first, second))
    candidate_count = len(row.candidates)
    padded = [1. if i in (first_id, second_id) else -4. for i in range(candidate_count)]
    padded += [-float('inf'), 1.25, 0., 0.]
    scores = pointer_scores(row, torch.tensor(padded))
    assert scores[-3:] == (1.25, 0., 0.)
    assert decode_pointer(row, padded).status == 'absent'
    permissive = decode_pointer(row, padded, absence_margin=.5)
    assert permissive.status == 'value' and permissive.span == first
    assert permissive.absence_logit_margin == .25
    labels = torch.tensor([padded[i] for i in (first_id, second_id)])
    expected = torch.tensor(padded).logsumexp(0) - labels.logsumexp(0)
    torch.testing.assert_close(pointer_loss(torch.tensor([padded]), ((first_id, second_id),)), expected)
