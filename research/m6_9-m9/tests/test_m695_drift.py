from copy import deepcopy
import json

import pytest
import torch

from scripts.m695_drift import _exclusive_index, language_delta, optimizer_state_sha256, verify_primary_assignment
from training.m695_language import digest


def test_fresh_replay_complement_excludes_used_ids_and_duplicate_documents():
    rows = [
        {'id': 'b-primary', 'text': 'seen', 'eligible': True},
        {'id': 'same-text', 'text': 'seen', 'eligible': True},
        {'id': 'new-first', 'text': 'independent', 'eligible': True},
        {'id': 'new-alias', 'text': 'independent', 'eligible': True},
        {'id': 'closed', 'text': 'unseen-test', 'eligible': False},
        {'id': 'new-second', 'text': 'another', 'eligible': True},
    ]
    chosen = _exclusive_index(rows, {'b-primary'}, id_key='id', text_key='text', admit=lambda row: row['eligible'])
    assert chosen == [2, 5]


def test_optimizer_fingerprint_checks_the_full_state_and_hyperparameters():
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    parameter.grad = torch.tensor([0.25, -0.5])
    optimizer.step()
    clone = torch.optim.AdamW([torch.nn.Parameter(parameter.detach().clone())], lr=0.02)
    clone.load_state_dict(deepcopy(optimizer.state_dict()))
    assert optimizer_state_sha256(optimizer) == optimizer_state_sha256(clone)
    entry = next(iter(clone.state.values()))
    entry['exp_avg_sq'][0] += 0.01
    assert optimizer_state_sha256(optimizer) != optimizer_state_sha256(clone)
    clone.load_state_dict(deepcopy(optimizer.state_dict()))
    clone.param_groups[0]['lr'] = 0.02
    assert optimizer_state_sha256(optimizer) != optimizer_state_sha256(clone)


def test_causal_language_contrast_preserves_each_panels_sign():
    off = {'archived': {'macro_ce': 2.2, 'narrative_ce': 2.4},
           'independent_dev': {'macro_ce': 3.1, 'narrative_ce': 3.0}}
    on = {'archived': {'macro_ce': 2.19, 'narrative_ce': 2.5},
          'independent_dev': {'macro_ce': 3.15, 'narrative_ce': 2.9}}
    deltas = language_delta(off, on)
    assert deltas['archived'] == pytest.approx({'macro_ce': -0.01, 'narrative_ce': 0.10})
    assert deltas['independent_dev'] == pytest.approx({'macro_ce': 0.05, 'narrative_ce': -0.10})


def test_replay_complement_requires_the_exact_executed_b_journal(tmp_path):
    journal = tmp_path / 'generator.jsonl'
    ids = [f'r{i}' for i in range(8)]
    pinned = {'clm': {'order_sha256': digest(ids[:4])}, 'assistant': {'order_sha256': digest(ids[4:])}}
    journal.write_text(json.dumps({'step': 1, 'natural': {'ids': ids}}) + '\n', encoding='utf-8')
    verify_primary_assignment(journal, pinned, updates=1)
    swapped = [ids[1], ids[0], *ids[2:]]
    journal.write_text(json.dumps({'step': 1, 'natural': {'ids': swapped}}) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='differs from the frozen plan'):
        verify_primary_assignment(journal, pinned, updates=1)
