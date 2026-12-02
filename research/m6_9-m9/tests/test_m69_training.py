import numpy as np
import pytest
import torch
from torch.nn import functional as F

from training.m69_training import (
    PROTOCOL, SOURCES, _batch, _check_qualification, _cycle_categories, _loss_by_source, _lr, read,
)


def test_pilot_replay_is_deterministic_balanced_and_without_replacement():
    groups = {"story": [1, 2, 3], "code": [4, 5], "text": [6, 7]}
    rows = _cycle_categories(groups, 7, 6909)
    assert rows == _cycle_categories(dict(reversed(list(groups.items()))), 7, 6909)
    assert set(rows[:3]) & {1, 2, 3}
    assert set(rows[:3]) & {4, 5}
    assert set(rows[:3]) & {6, 7}
    assert len(set(rows)) == 7
    with pytest.raises(ValueError, match="too small"):
        _cycle_categories(groups, 8, 6909)


def test_pilot_batch_preserves_document_boundaries_and_loss_masks():
    rows = [
        ("fact-1", np.array([1, 3]), np.array([-100, 2])),
        ("fact-2", np.array([1, 5, 3]), np.array([-100, 3, 2])),
        ("clm", np.array([1, 3, 4]), np.array([3, 4, 2])),
        ("assistant", np.array([1, 4, 5]), np.array([-100, -100, 2])),
    ]
    inputs, labels = _batch(rows, 4, 0)
    assert inputs.tolist() == [[1, 3, 0, 0], [1, 5, 3, 0], [1, 3, 4, 0], [1, 4, 5, 0]]
    assert labels.tolist() == [
        [-100, 2, -100, -100], [-100, 3, 2, -100], [3, 4, 2, -100], [-100, -100, 2, -100],
    ]
    targets = torch.from_numpy(labels)
    logits = torch.randn(4, 4, 7, generator=torch.Generator().manual_seed(6909), requires_grad=True)
    losses = _loss_by_source(logits, targets)
    weights = read(PROTOCOL)["loss_weights"]
    actual = sum(weights[name] * losses[name] for name in SOURCES)
    source_rows = (slice(0, 2), slice(2, 3), slice(3, 4))
    expected = sum(weights[name] * F.cross_entropy(
        logits[part].reshape(-1, 7), targets[part].reshape(-1), ignore_index=-100,
    ) for name, part in zip(SOURCES, source_rows, strict=True))
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad[targets.eq(-100)].count_nonzero() == 0
    assert logits.grad[targets.ne(-100)].count_nonzero() > 0
    with pytest.raises(ValueError, match="invalid context or target mask"):
        _batch(rows, 2, 0)


def test_pilot_schedule_warms_then_decays_with_fixed_endpoint():
    protocol = read(PROTOCOL)
    steps = [_lr(step, protocol) for step in range(protocol["updates"])]
    warmup = protocol["warmup_updates"]
    assert steps[0] > 0
    assert steps[warmup - 1] == steps[warmup] == max(steps) == protocol["peak_lr"]
    assert all(left > right for left, right in zip(steps[warmup:], steps[warmup + 1:]))
    assert steps[-1] == pytest.approx(protocol["peak_lr"] / 10)


def test_pilot_qualification_is_tied_to_source_geometry_and_backward():
    plan = {"source": {"path": "selected.pt"}, "source_model_tensor_sha256": "weights"}
    receipt = {
        "same_chunk_bf16_passed": True,
        "training_forward_backward": {"passed": True},
        "pilot_geometry": {"batch": 16, "length": 256},
        "origin": {"checkpoint": plan["source"], "model_tensor_sha256": "weights"},
    }
    _check_qualification(receipt, plan, (16, 256))
    for override in (
        {"same_chunk_bf16_passed": False},
        {"training_forward_backward": {"passed": False}},
        {"pilot_geometry": {"batch": 8, "length": 256}},
        {"origin": {"checkpoint": plan["source"], "model_tensor_sha256": "different"}},
    ):
        with pytest.raises(ValueError, match="CUDA qualification"):
            _check_qualification(receipt | override, plan, (16, 256))
