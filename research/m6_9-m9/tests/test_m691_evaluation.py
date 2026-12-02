"""Causal padded decoding should read each row's real last token."""

import pytest
import torch

from scripts.m691_evaluate import decode_batch


def test_decoding_uses_each_real_position_and_leaves_finished_row_alone():
    calls = []

    def forward(inputs):
        calls.append(inputs.clone())
        logits = torch.zeros((*inputs.shape, 16))
        logits[..., 1] = 100  # Forbidden BOS would otherwise win.
        logits[..., 2] = (inputs == 10) * 10
        logits[..., 6] = (inputs == 11) * 10
        logits[..., 11] = (inputs == 9) * 10
        return logits

    results = decode_batch(forward, [[10], [8, 9]], device='cpu', batch_size=3,
                           length=8, limit=3, check=lambda: None)

    assert results == [([2], 'eos'), ([11, 6], 'stop')]
    assert len(calls) == 2 and calls[0].shape == (3, 8)
    assert torch.equal(calls[0][0], calls[1][0])
    assert calls[1][1, :4].tolist() == [8, 9, 11, 0]
    assert not calls[1][2].any()


def test_decoding_validates_reserved_length_and_preserves_limit_stop():
    def forward(inputs):
        logits = torch.zeros((*inputs.shape, 16))
        logits[..., 11] = 1
        return logits

    assert decode_batch(forward, [[10]], device='cpu', batch_size=1, length=4,
                        limit=2, check=lambda: None) == [([11, 11], 'max_new_tokens')]
    with pytest.raises(ValueError, match='geometry'):
        decode_batch(forward, [[10, 11]], device='cpu', batch_size=1, length=3,
                     limit=2, check=lambda: None)
