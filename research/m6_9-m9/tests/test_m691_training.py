from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from training import m691_training as training


@dataclass
class Example:
    case_id: str
    group_id: str
    language: str
    messages: int


def _mock_plan(monkeypatch):
    protocol = {"updates": 3, "sequence_length": 256, "seed": 6910}
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
    examples = {arm: tuple(
        Example(f'{group}-{language}-{index}', f'{group}-{language}', language, index + offset)
        for group in range(3) for language in ('ru', 'en') for index in range(7)
    ) for arm, offset in [('A', 10), ('B', 20)]}

    def replay(prefix):
        return [(f'{prefix}-{index}', np.array([1, index + 10, 12]), np.array([-100, 10, 2]))
                for index in range(3)]

    monkeypatch.setattr(training, '_language_rows', lambda *_: replay('language'))
    monkeypatch.setattr(training, '_assistant_rows', lambda *_: replay('assistant'))
    from training import m68_data

    def encode(_tokenizer, value):
        labels = [-100, value, 2] if value != 99 else [value, value, 2]
        return {'input_ids': np.array([1, value, 12]), 'labels': np.array(labels)}

    monkeypatch.setattr(m68_data, 'encode_document', encode)
    return protocol, tokenizer, {}, examples


def test_matched_training_has_identical_replay_and_token_budget(monkeypatch):
    arguments = _mock_plan(monkeypatch)
    packets, schedule, counts = training._batch_plan(*arguments)
    _, repeated, _ = training._batch_plan(*arguments)
    assert schedule == repeated
    assert counts == {'grounding': 84, 'language_replay': 6, 'assistant_replay': 6}
    for (x, y), (a, b) in zip(packets['A'], packets['B'], strict=True):
        assert x.shape == y.shape == a.shape == b.shape == (16, 256)
        assert np.array_equal(x[-2:], a[-2:]) and np.array_equal(y[-2:], b[-2:])
        assert np.array_equal(y != -100, b != -100)
        assert not np.array_equal(x[:-2], a[:-2])


def test_matched_training_rejects_changed_target_length(monkeypatch):
    arguments = _mock_plan(monkeypatch)
    arguments[-1]['B'][0].messages = 99
    with pytest.raises(ValueError, match='target counts by row'):
        training._batch_plan(*arguments)


def test_qualification_is_tied_to_source_geometry_freeze_and_cache():
    plan = {'freeze': {'sha256': 'freeze'}, 'source': training.M69_CHECKPOINT,
            'source_model_tensor_sha256': training.M69_TENSORS, 'geometry': [16, 256]}
    runtime = {'dispatch': 'chunk', 'precision': 'bf16'}
    cache = {'path': 'work', 'records': {'kernel.autotune.json': 'pinned'}}
    receipt = dict(plan, status='PASS', historical_m652_gate='FAIL', runtime=runtime, autotune_after=cache,
                   **dict.fromkeys(('gradient', 'causality', 'batch_isolation'), {'passed': True}))
    training._admit(receipt, plan, runtime, cache)
    for change in ({'geometry': [8, 256]}, {'freeze': {}}, {'gradient': {'passed': False}},
                   {'runtime': {'dispatch': 'native'}}, {'source': {}}):
        with pytest.raises(ValueError, match='qualification'):
            training._admit(receipt | change, plan, runtime, cache)
    with pytest.raises(ValueError, match='autotune'):
        training._admit(receipt, plan, runtime, cache | {'records': {'kernel.autotune.json': 'edited'}})
