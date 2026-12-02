import json

import numpy as np
import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m691_protocol import checked_ref, read
from training.m694_data import TrainingStream
from training.m694_training import packets, replay_rows
from training.m695_training import batch_sha, grounding_batch, language_batch
from training.m696_protocol import ROOT, load_config, old_run, replay_pairs

pytestmark = pytest.mark.skipif(
    not (ROOT / 'experiments/m6_9_5/replay-catalog-v1/manifest.json').exists(),
    reason='Qualified historical replay artifacts are required',
)


def test_historical_joint_replay_preserves_frozen_grounding_rows_and_masks():
    config, _ = load_config()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    history = read(ROOT / 'configs/m6_9_4/experiment_v1.json')['training']
    for seed in (69411, 69423):
        known = read(old_run('D', seed))
        with checked_ref(known['generator']).open(encoding='utf-8') as f:
            first = json.loads(next(f))
        pair = TrainingStream(tokenizer, seed).packet(0)
        ground = grounding_batch(tokenizer, pair[1])
        inputs, entries = packets(tokenizer, pair, replay_rows(history, seed, config['tokenizer'])[0])
        assert entries[1]['batch_sha256'] == first['batch_sha256']
        assert all(np.array_equal(x[:14], y[:14]) for x, y in zip(ground, inputs[1], strict=True))


def test_diverse_replay_uses_exact_512_prefix_and_bounded_second_cycle():
    config, _ = load_config()
    seed = config['training']['seeds'][0]
    packets_v696, audit = replay_pairs(config, seed)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    receipt = read(old_run('B', seed))
    with checked_ref(receipt['generator']).open(encoding='utf-8') as log:
        old = [json.loads(line) for line in log]
    assert len(packets_v696) == 1024 and len(old) == 512
    for current, archived in zip(packets_v696[:512], old, strict=True):
        assert batch_sha(language_batch(tokenizer, current)) == archived['natural']['packet_sha256']
    for stats in audit['combined'].values():
        assert stats['positions'] == 4096 and stats['max_presentations'] <= 2
