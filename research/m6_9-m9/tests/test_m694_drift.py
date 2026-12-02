"""Regression guards for the separate M6.9.4 optimizer drift probe."""

from io import StringIO
import json
from pathlib import Path

import numpy as np
import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts import m694_drift as drift
from training.m694_data import TrainingStream
from training.m694_training import packets


@pytest.fixture(scope='module')
def packet():
    tokenizer = NativeTokenizer(Path('models/m3_tokenizer/tokenizer.json'))
    return tokenizer, TrainingStream(tokenizer).packet(0)


def test_replay_drift_requires_saturation_and_both_effect_thresholds():
    assert drift.describe_drift(2, 1, 2000, True)['outcome'] == 'SUBSTANTIAL'
    assert drift.describe_drift(2, 1, 2000, False)['outcome'] == 'INCONCLUSIVE_UNSATURATED'
    assert drift.describe_drift(2, 1.5, 2000, True)['outcome'] == 'BELOW_THRESHOLD'
    assert drift.describe_drift(2, 1, 2100, True)['outcome'] == 'BELOW_THRESHOLD'
    assert drift.describe_drift(2, 0, 2000, True)['on_over_off'] is None
    with pytest.raises(ValueError, match='Invalid'):
        drift.describe_drift(float('nan'), 1, 2000, True)


def test_crossed_teacher_uses_both_queries_with_full_context(packet):
    _, (_, fresh) = packet
    source = {case.case_id: case for case in fresh if case.view == 'base'}
    selected = drift.crossed_pairs(fresh)
    assert len(selected) == 6
    assert {len(case.facts) for case in source.values()} == {2, 3, 4}
    for index in range(0, len(selected), 2):
        first, second = selected[index:index + 2]
        assert {key for key, _ in first.facts} == {first.query_key, second.query_key}
        assert first.facts == second.facts
        for case in (first, second):
            assert case.prompt == source[case.case_id].prompt
            assert case.value == source[case.case_id].value


def test_source_packet_replay_replacement_preserves_grounding(packet, monkeypatch, tmp_path):
    tokenizer, pair = packet
    configured = {
        'training': {'seed': 69411},
        'evaluation': {'seed': 694051},
        'drift': {'updates': 2},
        'tokenizer': {},
    }
    replay = tuple(tuple((f'{kind}-{i}', np.array([8 + i, 9]), np.array([9, 2]))
                         for kind in ('clm', 'assistant')) for i in range(3))
    log = tmp_path / 'generator.jsonl'
    entries = []
    for i, rows in enumerate(replay, 1):
        _, schedule = packets(tokenizer, pair, rows)
        entries.append({'step': i, **schedule[1]})
    log.write_text(''.join(json.dumps(row) + '\n' for row in entries), encoding='utf-8')
    monkeypatch.setattr(drift, 'replay_rows', lambda *_: replay)
    monkeypatch.setattr(drift, 'checked_ref', lambda pin: pin)
    receipt = {'seed': 69411, 'steps': 256, 'phase': 'pilot', 'freeze': 'frozen', 'generator': log}
    cases, first, original, steps = drift.source_packets(configured, 'frozen', tokenizer, receipt)
    assert cases == pair[1]
    assert original['batch_sha256'] == entries[0]['batch_sha256']
    for i, ((ids, labels), plan) in enumerate(steps, 1):
        assert np.array_equal(first[0][:-2], ids[:-2])
        assert np.array_equal(first[1][:-2], labels[:-2])
        assert not np.array_equal(first[0][-2:], ids[-2:])
        assert plan['replay_ids'] == entries[i]['replay_ids']
    entries[0]['batch_sha256'] = 'incorrect'
    log.write_text(''.join(json.dumps(row) + '\n' for row in entries), encoding='utf-8')
    with pytest.raises(ValueError, match='exposed B training packet'):
        drift.source_packets(configured, 'frozen', tokenizer, receipt)


def test_saturation_counts_consecutive_post_update_losses(monkeypatch):
    post_update = iter([0.04, 0.06, 0.05, 0.04, 0.03, 0.04])
    monkeypatch.setattr(drift, 'take_step', lambda *args, **kwargs: {'CE': {'grounding': 0.001}})
    monkeypatch.setattr(drift, 'batch_losses', lambda *_: {'grounding': next(post_update)})
    config = {'drift': {'max_saturation_updates': 64, 'saturation_grounding_ce_max': 0.05,
                        'saturation_consecutive': 4, 'lr': 1e-5},
              'training': {'optimizer': {'clip_norm': 1.0}}}
    log = StringIO()
    result = drift.saturation(None, None, 'batch', config, lambda: None, log, {})
    assert result == {'attained': True, 'steps': 6, 'last_grounding_ce': 0.04, 'last_consecutive': 4}
    assert [json.loads(row)['saturation_consecutive'] for row in log.getvalue().splitlines()] == [1, 0, 1, 2, 3, 4]
