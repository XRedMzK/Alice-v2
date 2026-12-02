import hashlib

import numpy as np
import torch

from alice.native.tokenizer import NativeTokenizer
from training.m694_data import TrainingStream
from training.m695_protocol import ROOT
from training.m695_training import batch_sha, grounding_batch, kl_loss, kl_support


def test_stream_grounding_keeps_geometry_and_supervision_isolated():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    _, cases = TrainingStream(tokenizer).packet(0)
    batch = grounding_batch(tokenizer, cases)
    ids, labels = batch
    assert ids.shape == labels.shape == (16, 256)
    assert np.all(labels[14:] == -100)
    assert np.all(ids[14:] == tokenizer.pad_token_id)
    assert (labels == tokenizer.eos_token_id).sum() == 14
    assert batch_sha(batch) == hashlib.sha256(ids.tobytes() + labels.tobytes()).hexdigest()


def test_kl_uses_teacher_to_student_at_normalized_masked_positions_only():
    labels = np.array([[12, -100, 12, 12, 12], [-100, -100, -100, -100, -100], [11, 11, -100, -100, 11]])
    mask = torch.from_numpy(kl_support(labels, 2))
    assert mask.sum().item() == 4 and not mask[1].any() and not mask[labels == -100].any()
    teacher = torch.arange(3 * 5 * 4, dtype=torch.float32).view(3, 5, 4) % 3
    student = (teacher.flip(-1) + 0.2).requires_grad_()
    temperature = 2.0
    reference = (teacher[mask] / temperature).log_softmax(-1)
    actual = kl_loss(student, reference, mask, temperature)
    expected = (reference.exp() * (reference - (student[mask] / temperature).log_softmax(-1))).sum(-1).mean() * 4
    assert torch.allclose(actual, expected)
    actual.backward()
    assert torch.count_nonzero(student.grad[~mask]) == 0
