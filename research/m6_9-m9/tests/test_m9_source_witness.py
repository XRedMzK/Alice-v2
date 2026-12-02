import json

import pytest

from alice.runtime.m9_source_witness import GroundedReading, parse_reading, witness_payloads


def completion(evidence, label, reason='stop'):
    data = json.dumps({'цитата': evidence, 'вывод': label}, ensure_ascii=False)
    return {'choices': [{'finish_reason': reason, 'message': {'content': data}}]}


def test_opposite_label_orders_require_independent_literal_evidence():
    text = 'Подкладка белая, а твой значок синий.'
    literal = 'твой значок синий'
    positive = GroundedReading('support', literal)
    assert parse_reading(text, 'синий', 0, completion(literal, '1')) == positive
    assert parse_reading(text, 'синий', 1, completion(literal, '2')) == positive
    assert parse_reading(text, 'синий', 1, completion(literal, '1')).interpretation == 'unknown'
    assert parse_reading(text, 'синий', 0, completion('синий', '2')) == GroundedReading('unknown', 'синий')
    assert parse_reading(text, 'синий', 1, completion('носит чужой значок', '3')) == GroundedReading('unknown')


def test_unfinished_generation_is_uncertain_and_invalid_transport_can_retry():
    text = 'Ты выбираешь вафли.'
    assert parse_reading(text, 'вафли', 0, completion('', '1', 'length')) == GroundedReading('unknown')
    with pytest.raises(RuntimeError):
        parse_reading(text, 'вафли', 0, {'choices': []})
    with pytest.raises(RuntimeError):
        parse_reading(text, 'вафли', 0, {'choices': [{'finish_reason': 'stop'}]})


def test_requests_contain_only_this_source_and_the_typed_proposition():
    text = 'В конце прогулки ты пришла домой в Твери.'
    pair = witness_payloads(text, 'place', 'Твери', 'Тверь')
    assert len(pair) == 2
    assert pair[0]['messages'][0] != pair[1]['messages'][0]
    for payload in pair:
        assert payload['chat_template_kwargs'] == {'enable_thinking': False}
        assert payload['cache_prompt'] is False and payload['max_tokens'] == 128
        user = json.loads(payload['messages'][1]['content'])
        assert user['реплика'] == text
        assert user['фрагмент значения в исходной форме'] == 'Твери'
        assert 'Тверь' in user['проверяемое утверждение']
    with pytest.raises(ValueError):
        witness_payloads(text, 'place', 'Тверь', 'Тверь')
