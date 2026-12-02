"""Regression coverage for the old SFT ABI and crossed answer likelihood probes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.m692_diagnose import checked_document, pair_layout, scored_rows
from training import m68_data


class ByteFixture:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def encode_user_text(self, text):
        return [byte + 7 for byte in text.encode('utf-8')]

    def literal_bytes(self, ids):
        return bytes(i - 7 for i in ids if i >= 7)


def case(key, *, answer, facts=(('K1', 'green'), ('K2', 'brown'))):
    context = '\n'.join(f'[{slot}]: {value}' for slot, value in facts)
    prompt = f'{context}\nWhat is the value for [{key}]?'
    return SimpleNamespace(context=context, facts=facts, case_id=key, query_key=key, answer=answer, prompt=prompt,
                           messages=[{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}])


def test_query_bytes_and_final_prefix_label_with_same_facts():
    tokenizer = ByteFixture()
    a, b = case('K1', answer='green'), case('K2', answer='brown')
    da, db = (checked_document(c, tokenizer, tokenizer) for c in (a, b))
    layout = pair_layout(a, b, da, db, tokenizer)
    assert bytes.fromhex(layout['left_query_token_bytes_hex']) == b'1'
    assert bytes.fromhex(layout['right_query_token_bytes_hex']) == b'2'
    assert layout['last_nonpadding_index'] == da['prompt_tokens'] - 1
    assert da['labels'][layout['last_nonpadding_index']] == tokenizer.encode_user_text('green')[0]
    assert (da['labels'][:layout['last_nonpadding_index']] == -100).all()
    assert da['labels'][-1] == 2

    unrelated_fact_changed = case('K2', answer='brown', facts=(('K1', 'lilac'), ('K2', 'brown')))
    with pytest.raises(ValueError, match='Only the queried key'):
        pair_layout(a, unrelated_fact_changed, da, db, tokenizer)


def test_reject_answer_leak_and_off_by_one_label(monkeypatch):
    tokenizer = ByteFixture()
    real = m68_data.encode_document

    def bad_document(*args):
        doc = real(*args)
        doc['labels'][doc['prompt_tokens'] - 2] = 10
        return doc

    monkeypatch.setattr(m68_data, 'encode_document', bad_document)
    with pytest.raises(ValueError, match='shifted labels'):
        checked_document(case('K1', answer='green'), tokenizer, tokenizer)


def test_log_likelihood_separates_eos_from_value_and_ignores_prefix_logits():
    doc = {'prompt_tokens': 3, 'input_ids': np.array([1, 8, 9, 10, 11]),
           'labels': np.array([-100, -100, 10, 11, 2])}
    logits = torch.zeros(1, 5, 16)
    logits[0, 2, 10] = 5
    logits[0, 3, 11] = 6
    logits[0, 4, 2] = -4
    scored = scored_rows(logits, [doc])[0]
    expected = logits[0].log_softmax(dim=-1)
    assert scored['response_sum'] == pytest.approx(float(expected[2, 10] + expected[3, 11]))
    assert scored['response_mean'] == pytest.approx(scored['response_sum'] / 2)
    assert scored['eos_log_probability'] == pytest.approx(float(expected[4, 2]))
    assert scored['answer_tokens'] == 2
