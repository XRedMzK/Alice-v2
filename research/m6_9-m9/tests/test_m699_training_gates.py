import shutil

import pytest

from scripts.m696_statistics import noninferiority_power
from scripts.m699_holdout import require_development_lock
from training.m699_checkpoint import load_restart, restart_state, restore_restart, save_restart
from training.m699_protocol import power_design, single_power


def test_larger_power_design_accounts_for_intersection():
    assert single_power(512, .22) == pytest.approx(noninferiority_power(512, .22), abs=1e-11)
    config = {'evaluation': {'holdout_group_options': [1024, 1536], 'ni_alpha_one_sided': .05, 'power_target': .80},
              'selection': {'four_record_noninferiority_margin': .05}}
    plan = power_design(config, {'a': .22, 'b': .22, 'c': .22})
    assert plan['size'] == 1536
    assert plan['candidate_sizes']['1024']['joint_lower'] < .4
    assert plan['candidate_sizes']['1536']['joint_lower'] >= .8


@pytest.mark.parametrize('blocker', ('grounding', 'language', 'generation', 'recurrent_errors', 'reload'))
def test_failed_dev_gate_keeps_holdout_locked(blocker):
    names = ('grounding', 'language', 'generation', 'recurrent_errors', 'reload')
    certificate = {'kind': 'alice.m699.selection.v1', 'status': 'PASS', 'execution': 'PASS', 'selected': 'D2',
                   'eligible': True, 'promotion': 'PENDING_HOLDOUT', 'holdout_status': 'ELIGIBLE_PENDING_LOCK',
                   'holdout_design': {'locked_group_count': 1536},
                   'by_arm': {'D2': {name: 'PASS' for name in names}}}
    require_development_lock(certificate)
    certificate['by_arm']['D2'][blocker] = 'FAIL'
    with pytest.raises(ValueError, match='stay closed'):
        require_development_lock(certificate)


@pytest.mark.skipif(shutil.which('zstd') is None, reason='Lossless optimizer sidecars use zstd')
def test_restart_roundtrip_preserves_adamw_and_rng(tmp_path, monkeypatch):
    import random
    import numpy as np
    import torch

    from training import m68_evaluation, m691_protocol

    monkeypatch.setattr(m68_evaluation, 'ROOT', tmp_path)
    monkeypatch.setattr(m691_protocol, 'ROOT', tmp_path)
    device = 'cpu'
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    saved = restart_state(optimizer, device)
    checkpoint = {'path': 'old.pt', 'bytes': 100, 'sha256': 'unchanged'}
    pin = save_restart(tmp_path/'checkpoint-state.zst', saved, checkpoint, 1)
    reference = (random.random(), np.random.rand(), torch.rand(2))
    restored = torch.optim.AdamW(model.parameters(), lr=.01)
    with pytest.raises(ValueError, match='another checkpoint'):
        load_restart(pin, {**checkpoint, 'bytes': 200}, 1)
    restore_restart(load_restart(pin, checkpoint, 1), restored, device)
    assert reference[:2] == (random.random(), np.random.rand())
    assert torch.equal(reference[2], torch.rand(2))
    assert restored.param_groups[0]['lr'] == .001
    for expected, resumed in zip(optimizer.state.values(), restored.state.values(), strict=True):
        assert expected.keys() == resumed.keys()
        assert all(torch.equal(value, resumed[key]) for key, value in expected.items())
