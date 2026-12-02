import pytest

from alice.runtime.m9_literal_binding import bind_literal_proposal
from alice.runtime.m9_semantic import Binding


@pytest.mark.parametrize('literal', ['Мы идём домой', 'Я  вышла — скоро вернусь!', 'Не звони!',
                                     'Я здесь: вернусь в семь.', 'Первые шаги'])
def test_entire_quoted_inscription_retains_its_exact_written_bytes(literal):
    source = f'При проверке станка на жетоне ясно видно «{literal}».'
    for proposal in (literal, f'«{literal}»'):
        result = bind_literal_proposal(source, 'fact', proposal)
        assert result.value == literal
        assert result.span in source


@pytest.mark.parametrize(('source','domain','proposal'), [
    ('На металле «Мы ждём дома завтра».', 'fact', 'ждём дома'),
    ('Мы ждём дома завтра.', 'fact', 'Мы ждём дома'),
    ('В названии стоит «Мы ждём дома».', 'name', 'Мы ждём дома'),
    ('Я перенёс на бумагу «Мы ждём дома.', 'fact', 'Мы ждём дома'),
    ('Подписано «!!!».', 'fact', '!!!'),
    ('Написано «Мы ушли в дом по дороге к дому утром».', 'fact',
     'Мы ушли в дом по дороге к дому утром'),
    ('Городок Тверьград соседствует с Тверью.', 'place', 'Тверь'),
])
def test_nominal_binding_cannot_borrow_partial_or_absent_quoted_text(source, domain, proposal):
    assert bind_literal_proposal(source, domain, proposal) is None


def test_previously_witnessed_physical_span_and_canonical_value_are_preserved():
    source = 'Твоя квартира находится в Твери.'
    assert bind_literal_proposal(source, 'place', 'в Твери') == Binding('в Твери', 'Тверь')
