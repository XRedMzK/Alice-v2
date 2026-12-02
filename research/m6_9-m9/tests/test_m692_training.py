"""Regression checks for independent paired answers and ranking gradients."""

import numpy as np
import pytest
import torch

from training.m691_data import BindingCase
from training.m692_training import GEOMETRY, RANK_ROWS, _contexts, _packet, ranking_loss, value_logprobs


def test_value_scores_normalize_each_full_value_and_exclude_eos():
    logits = torch.tensor([[[0., 1., 2.], [3., 2., 1.], [1., 0., 2.]],
                           [[2., 0., 1.], [0., 3., 2.], [1., 2., 3.]]], requires_grad=True)
    labels = torch.tensor([[1, 2, 2], [1, 2, -100]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    scores = value_logprobs(logits, labels, mask)
    logp = logits.log_softmax(-1)
    torch.testing.assert_close(scores, torch.stack(((logp[0, 0, 1] + logp[0, 1, 2]) / 2, logp[1, 0, 1])))
    scores.sum().backward()
    assert torch.count_nonzero(logits.grad[~mask]) == 0


def test_pairwise_loss_improves_correct_and_suppresses_competing_value():
    logits = torch.zeros((2 * RANK_ROWS, 3, 4), requires_grad=True)
    labels = torch.full((2 * RANK_ROWS, 3), 1)
    mask = torch.tensor([[True, False, False]] * (2 * RANK_ROWS))
    loss, correct, wrong = ranking_loss(logits, labels, mask, .35)
    torch.testing.assert_close(correct, wrong)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(.35)))
    loss.backward()
    assert (logits.grad[:RANK_ROWS, 0, 1] < 0).all()
    assert (logits.grad[RANK_ROWS:, 0, 1] > 0).all()
    assert torch.count_nonzero(logits.grad[:, 1:]) == 0


class TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode_user_text(self, text):
        return [7 + sum(map(ord, word)) % 128 for word in text.split()]


def example(language, view, key_slot, *, absence=False):
    facts = (("A", "blue cup"), ("B", "glass green ball")) if not absence else (("B", "glass green ball"),)
    context = "A blue cup. B glass green ball." if not absence else "B glass green ball."
    key = "A" if key_slot == 0 else "B"
    value = dict(facts).get(key)
    answer = "unknown" if absence else value + (" is listed" if view == "expanded" else "")
    prompt = f"{context} Query {key}?"
    group = f"train-{language}-0"
    return BindingCase(f"{group}-{view}-{key_slot}", group, "train", language, view, "shared_name", key,
                       facts, None, prompt, answer, view, key_slot, None if absence else key_slot, 0, context, None)


def test_packet_preserves_causal_single_questions_and_masks_wrong_rows_from_ce():
    cases = []
    for language in ("ru", "en"):
        cases.extend(example(language, view, slot) for view in ("base", "expanded", "value_swap") for slot in (0, 1))
        cases.append(example(language, "absent", 0, absence=True))
    positive, absent = _contexts(cases, 0)
    replay = [("clm", np.array([1, 9]), np.array([9, 2])),
              ("sft", np.array([1, 10]), np.array([-100, 2]))]
    packet = _packet(TinyTokenizer(), positive, absent, replay)
    assert packet.ids.shape == GEOMETRY
    assert (packet.ce_labels[RANK_ROWS:2 * RANK_ROWS] == -100).all()
    assert (packet.ce_labels[:RANK_ROWS] != -100).any()
    assert list(packet.value_mask[:RANK_ROWS].sum(-1)) == [2, 3] * 3
    assert list(packet.value_mask[RANK_ROWS:2 * RANK_ROWS].sum(-1)) == [3, 2] * 3
    for row in range(RANK_ROWS):
        index = np.flatnonzero(packet.value_mask[row])[0]
        np.testing.assert_array_equal(packet.ids[row, :index + 1], packet.ids[row + RANK_ROWS, :index + 1])
        assert not packet.value_mask[row, packet.eos_positions[row]]
        assert packet.ranked_labels[row, packet.eos_positions[row]] == TinyTokenizer.eos_token_id
    assert not packet.value_mask[2 * RANK_ROWS:].any()
    assert packet.ce_labels[-2:, :2].tolist() == [[9, 2], [-100, 2]]

    with pytest.raises(ValueError, match="separate documents"):
        _contexts([cases[0], cases[0], *cases[2:]], 0)
