import hashlib

import pytest

from alice.runtime.m9_extractive_bearer import shared_alternative
from alice.runtime.m9_source_witness import GroundedReading
from scripts import m9_bearer_setup as setup


def interval(text, part, *, last=False):
    index = text.rindex(part) if last else text.index(part)
    return index, index + len(part)


def test_corroboration_binds_both_answers_and_counter_to_one_occurrence():
    text = 'Чехол был разорван. На этом чехле написано «Яр». Твой жетон лежит рядом.'
    alt = shared_alternative(text, 'fact', 'Яр', (interval(text, 'На этом чехле'), interval(text, 'чехле')))
    assert alt.lemma == 'чехол'
    support = GroundedReading('support', 'написано «Яр»')
    assert alt.corroborated((support, GroundedReading('counter', 'На этом чехле написано')))
    assert not alt.corroborated((support, GroundedReading('counter', 'Чехол был разорван')))
    assert not alt.corroborated((support, GroundedReading('support', 'На этом чехле написано')))
    assert not alt.corroborated((support, GroundedReading('counter', 'В чехле')))


def test_separate_bearer_occurrences_and_ambiguous_citations_abstain():
    text = 'В чехле лежит жетон. Слово «Луг» видно в чехле, а затем в чехле исчезло.'
    first, last = interval(text, 'чехле'), interval(text, 'чехле', last=True)
    assert shared_alternative(text, 'fact', 'Луг', (first, last)) is None
    alt = shared_alternative(text, 'fact', 'Луг', (last, last))
    counter = GroundedReading('counter', 'в чехле')
    assert not alt.corroborated((counter, counter))


@pytest.mark.parametrize('answers', [('на жетоне', 'жетоне'), ('папка', 'жетоне'),
                                    ('папка на жетоне', 'папка'), ('Лес', 'Лес')])
def test_target_competition_and_the_value_itself_cannot_establish_an_alternative(answers):
    text = 'Видна папка на жетоне с текстом «Лес».'
    assert shared_alternative(text, 'fact', 'Лес', tuple(interval(text, s) for s in answers)) is None


def test_offline_setup_verifies_before_atomic_publication_and_rejects_foreign_content(tmp_path, monkeypatch):
    path = tmp_path / 'published'
    snapshot = tmp_path / 'offline'
    snapshot.mkdir()
    data = {'config.json': b'config', 'model.safetensors': b'weights'}
    files = {n: {'size': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n,b in data.items()}
    for n,b in data.items():
        (snapshot / n).write_bytes(b)
    monkeypatch.setattr(setup, 'BASE', path)
    monkeypatch.setattr(setup, 'release', lambda: {'files': files})
    assert setup.install(snapshot) == setup.verify() == path
    (path / 'config.json').chmod(0o644)
    (path / 'config.json').write_bytes(b'broken')
    (snapshot / 'model.safetensors').write_bytes(b'invalid')
    with pytest.raises(ValueError, match='SHA-256'):
        setup.install(snapshot)
    assert (path / 'config.json').read_bytes() == b'broken'
    (snapshot / 'model.safetensors').write_bytes(data['model.safetensors'])
    assert setup.install(snapshot) == path
    (path / 'unrelated').write_bytes(b'retain')
    with pytest.raises(ValueError, match='Unexpected'):
        setup.install(snapshot)
    assert (path / 'unrelated').read_bytes() == b'retain'


def test_subword_of_another_noun_cannot_supply_a_bearer_position():
    text = 'На кассете выгравировали «Река».'
    part = interval(text, 'кассе')
    assert shared_alternative(text, 'fact', 'Река', (part, part)) is None
