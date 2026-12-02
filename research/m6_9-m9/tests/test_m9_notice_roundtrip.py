from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from alice.memory import m8_neural
from alice.memory.m72_codec import DOMAINS, EventCodec
from alice.runtime.m9_acquisition import Observation
from alice.runtime.m9_context import digest
from alice.runtime.m9_executive import Executive, Policy
from training.m8_runtime import LifecycleRuntime, decode_observation
from test_m9_neural import make_backend


def test_qualified_fast_writer_receives_exact_punctuation_and_unchanged_old_notices(monkeypatch):
    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / 'models/m7-qwen3-0.6b', local_files_only=True)
    cfg = Qwen3Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    core = SimpleNamespace(device='cpu', tokenizer=tokenizer, model=model, _execution_lock=RLock(),
                           encode=lambda system, question: tokenizer(question, return_tensors='pt'))
    engine = SimpleNamespace(core=core, bridge=SimpleNamespace(codec=EventCodec(16, 12, 8, 313)),
                             config={'max_event_tokens': 32, 'layer': 0, 'system_prompt': 'Алиса'})
    original = m8_neural.event_ids
    writes = []

    def record(core, value, max_tokens):
        ids = original(core, value, max_tokens)
        writes.append((value, ids.tolist()))
        return ids

    monkeypatch.setattr(m8_neural, 'event_ids', record)
    for value, notice in [('Стоп.', Observation('fact', 'Стоп.').canonical),
                          ('Стоп...', Observation('fact', 'Стоп...').canonical),
                          ('Стоп…', Observation('fact', 'Стоп…').canonical),
                          ('Чай', 'Ты любишь Чай.')]:
        expected = 'preference' if value == 'Чай' else 'fact'
        assert decode_observation(notice) == (expected, value)
        fast = LifecycleRuntime.encode_fast(engine, notice)
        assert writes[-1] == (value, tokenizer.encode(value, add_special_tokens=False))
        assert fast['domains'].tolist() == [DOMAINS.index(expected)] and torch.isfinite(fast['weights']).all()


def test_legacy_signed_notice_retains_its_bytes_and_idempotence(tmp_path):
    backend = make_backend(tmp_path / 'neural')
    delivered = 'Текст исходной реплики.'
    old_notice = 'На твоём жетоне написано слово Дома.'
    ticket = backend.prepare_write('old', digest(delivered), old_notice)
    backend.acquire('old', old_notice, digest(delivered))
    assert backend.restore_write('old', digest(delivered), ticket) == old_notice
    assert decode_observation(old_notice) == ('fact', 'Дома')
    assert backend.already_acquired('old', digest(delivered))
    assert backend.acquire('old', old_notice, digest(delivered))['idempotent']
    path, = (tmp_path / 'neural').rglob('episodes/*.json')
    assert backend.store._mem._read_signed(path)['observation'] == old_notice


@pytest.mark.parametrize('value', [' Ветер', 'Ветер ', '\u00a0Ветер', 'Ве\nтер'])
def test_unrepresentable_whitespace_is_never_committed_as_a_different_value(tmp_path, value):
    backend = make_backend(tmp_path / 'neural')
    backend.observation = lambda text: Observation('fact', value)
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as app:
        receipt = app.chat('Я передаю тебе точные символы надписи.', 'literal')
        assert not receipt['acquired'] and backend.status()['seen'] == 0
        assert app.chat('Я передаю тебе точные символы надписи.', 'literal') == receipt


def test_native_tokenizer_preserves_exact_unicode_before_a_new_signed_write(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(
        Path(__file__).resolve().parents[1] / 'models/m7-qwen3-0.6b', local_files_only=True)
    # M8 generates text with decode(ids, skip_special_tokens=True). The frozen
    # tokenizer uses the same space-preserving setting at both ends of memory.
    assert not tokenizer.clean_up_tokenization_spaces
    backend = make_backend(tmp_path / 'neural')
    backend.runtime.core.tokenizer = tokenizer
    backend.generate = lambda text, history=(): {'text': 'Принято.'}
    values = ['Е\u0308ж', 'Краи\u0306', 'Å', 'Ёж', 'Край', 'Å', 'Га\u0301лка', 'Кот 🐈', 'Мы  здесь!', 'Стоп...']
    from alice.runtime.m9_literal_binding import bind_literal_proposal

    def observation(text):
        literal = text.split('«', 1)[1].split('»', 1)[0]
        bound = bind_literal_proposal(text, 'fact', literal)
        assert bound and bound.value == literal
        return Observation('fact', bound.value)

    backend.observation = observation
    signed_count = 0
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as app:
        for index, literal in enumerate(values):
            ids = tokenizer.encode(literal, add_special_tokens=False)
            native_echo = tokenizer.decode(ids, skip_special_tokens=True)
            assert native_echo == tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            writable = native_echo == literal
            assert writable == (index >= 3)
            assert backend.can_encode(literal) == writable
            source = f'В центре твоего жетона мастер начертил «{literal}».'
            delivery = f'unicode-{index}'
            result = app.chat(source, delivery)
            assert result['acquired'] == writable and app.chat(source, delivery) == result
            assert backend.already_acquired(delivery, digest(source)) == writable
            if writable:
                signed_count += 1
            assert backend.status()['seen'] == signed_count
    signed = {backend.store._mem._read_signed(path)['observation']
              for path in (tmp_path / 'neural').rglob('episodes/*.json')}
    assert {decode_observation(item)[1] for item in signed} == set(values[3:])


def test_previous_non_nfc_signed_notice_keeps_its_source_and_idempotency(tmp_path):
    backend = make_backend(tmp_path / 'neural')
    tokenizer = AutoTokenizer.from_pretrained(
        Path(__file__).resolve().parents[1] / 'models/m7-qwen3-0.6b', local_files_only=True)
    backend.runtime.core.tokenizer = tokenizer
    backend.generate = lambda text, history=(): {'text': 'Принято.'}
    literal = 'Е\u0308ж'
    source = f'В центре твоего жетона мастер начертил «{literal}».'
    notice = Observation('fact', literal).canonical
    ticket = backend.prepare_write('old-unicode', digest(source), notice)
    # Reconstruct a pre-upgrade signed event through the original authenticated store.
    backend.acquire('old-unicode', notice, digest(source))
    episode, = (tmp_path / 'neural').rglob('episodes/*.json')
    original_bytes = episode.read_bytes()
    assert not backend.can_encode(literal)
    assert backend.restore_write('old-unicode', digest(source), ticket) == notice
    backend.observation = lambda _: pytest.fail('An existing signed event was reclassified')
    with Executive(tmp_path, backend, Policy(idle_seconds=60)) as app:
        receipt = app.chat(source, 'old-unicode')
        assert receipt['acquired'] and app.chat(source, 'old-unicode') == receipt
        assert backend.status()['seen'] == 1
    assert episode.read_bytes() == original_bytes
    assert backend.store._mem._read_signed(episode)['observation'] == notice
